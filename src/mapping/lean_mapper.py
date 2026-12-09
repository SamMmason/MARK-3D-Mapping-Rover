#!/usr/bin/env python3
"""Minimal ROS 2 ZED map-frame RGB mapper. One binary PLY, no raw logs."""
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformListener, TransformException

VERTEX = np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])


def unpack(msg, stride, minimum, maximum):
    fields = {f.name:f for f in msg.fields}
    color = 'rgb' if 'rgb' in fields else 'rgba' if 'rgba' in fields else None
    if color is None or any(k not in fields for k in ('x','y','z')):
        raise ValueError('Expected x,y,z and packed rgb/rgba fields')
    if any(fields[k].datatype != 7 for k in ('x','y','z')) or fields[color].datatype not in (6,7):
        raise ValueError('Expected float32 XYZ and 32-bit packed RGB')
    e = '>' if msg.is_bigendian else '<'
    names = ['x','y','z',color]
    dt = np.dtype(dict(names=names,formats=[e+'f4']*3+[e+'u4'],
        offsets=[fields[k].offset for k in names],itemsize=msg.point_step))
    v = np.ndarray((msg.height,msg.width),dtype=dt,buffer=msg.data,
                   strides=(msg.row_step,msg.point_step))[::stride,::stride]
    p = np.stack([v[k] for k in names[:3]],axis=-1).reshape(-1,3)
    d2 = np.einsum('ij,ij->i',p,p)
    good = np.isfinite(p).all(axis=1)&(d2>=minimum**2)&(d2<=maximum**2)
    return p[good],v[color].reshape(-1)[good].astype(np.uint32)


def transform(p,t):
    q=t.rotation
    x,y,z,w=np.array([q.x,q.y,q.z,q.w],dtype=float)
    norm=np.linalg.norm([x,y,z,w])
    if not np.isfinite(norm) or norm<1e-12: raise ValueError('Invalid TF quaternion')
    x,y,z,w=np.array([x,y,z,w])/norm
    R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype=np.float32)
    return p@R.T+np.array([t.translation.x,t.translation.y,t.translation.z],dtype=np.float32)


class Ply:
    def __init__(self,path):
        self.f=open(path,'w+b'); self.count=0
        self.f.write(b'ply\nformat binary_little_endian 1.0\nelement vertex ')
        self.offset=self.f.tell(); self.f.write(b'00000000000000000000\n')
        self.f.write(b'property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        self.checkpoint()
    def append(self,p,c):
        a=np.empty(len(p),dtype=VERTEX)
        a['x'],a['y'],a['z']=p.T
        a['red']=(c>>16)&255; a['green']=(c>>8)&255; a['blue']=c&255
        self.f.write(a.tobytes()); self.count+=len(a)
    def checkpoint(self):
        self.f.flush(); end=self.f.tell(); self.f.seek(self.offset)
        self.f.write(f'{self.count:020d}'.encode('ascii')); self.f.flush(); self.f.seek(end)
    def close(self):
        if not self.f.closed: self.checkpoint(); self.f.close()


class LeanMapper(Node):
    def __init__(self):
        super().__init__('lean_mapper')
        defaults=dict(cloud_topic='/zed/zed_node/point_cloud/cloud_registered',map_frame='map',
                      save_dir=str(Path.home()/'zed_mapper'/'zed_mapper'/'maps'),
                      max_rate_hz=8.0,image_stride=2,voxel_size=0.05,min_distance=0.3048,
                      max_distance=5.0,tf_timeout=0.8,queue_size=8,header_interval=5.0)
        self.cfg={k:self.declare_parameter(k,v).value for k,v in defaults.items()}
        c=self.cfg
        if c['max_rate_hz']<=0 or c['image_stride']<1 or c['queue_size']<1 or c['tf_timeout']<=0 or c['header_interval']<=0 or c['voxel_size']<0 or not 0<=c['min_distance']<c['max_distance']:
            raise ValueError('Invalid mapper parameters')
        self.pending=deque(); self.last_stamp=None; self.scans=0; self.dropped=0; self.skipped=0
        self.buffer=Buffer(cache_time=Duration(seconds=15.0)); self.listener=TransformListener(self.buffer,self)
        folder=Path(c['save_dir']).expanduser(); folder.mkdir(parents=True,exist_ok=True)
        self.path=folder/('lean_map_'+datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')+'.ply')
        self.ply=Ply(self.path); self.last_report=time.monotonic()
        self.sub=self.create_subscription(PointCloud2,c['cloud_topic'],self.receive,qos_profile_sensor_data)
        self.timer=self.create_timer(0.02,self.process)
        self.get_logger().info(f'Writing only {self.path}; Ctrl+C finalizes it.')
    def receive(self,msg):
        stamp=Time.from_msg(msg.header.stamp).nanoseconds
        if stamp<=0 or (self.last_stamp is not None and stamp<=self.last_stamp):
            self.skipped+=1; return
        if self.last_stamp is not None and stamp-self.last_stamp<1e9/self.cfg['max_rate_hz']:
            self.skipped+=1; return
        self.last_stamp=stamp
        if len(self.pending)>=self.cfg['queue_size']:
            self.pending.popleft(); self.dropped+=1
        self.pending.append((time.monotonic(),msg))
    def process(self):
        c=self.cfg
        if self.pending:
            arrival,msg=self.pending[0]
            try:
                # Use the ZED map pose at the cloud timestamp, including camera extrinsics.
                tf=self.buffer.lookup_transform(c['map_frame'],msg.header.frame_id,Time.from_msg(msg.header.stamp),timeout=Duration(seconds=0.0))
            except TransformException:
                if time.monotonic()-arrival>c['tf_timeout']:
                    self.pending.popleft(); self.dropped+=1
            else:
                self.pending.popleft()
                try:
                    p,col=unpack(msg,c['image_stride'],c['min_distance'],c['max_distance'])
                    p=transform(p,tf.transform)
                    good=np.isfinite(p).all(axis=1); p,col=p[good],col[good]
                    if c['voxel_size']>0 and len(p):
                        keys=np.floor(p/c['voxel_size']).astype(np.int64)
                        _,idx=np.unique(keys,axis=0,return_index=True)
                        p,col=p[idx],col[idx]
                    self.ply.append(p,col); self.scans+=1
                except (ValueError,TypeError) as e:
                    self.dropped+=1; self.get_logger().warning(str(e))
        now=time.monotonic()
        if now-self.last_report>=c['header_interval']:
            self.ply.checkpoint(); self.last_report=now
            self.get_logger().info(f'Scans {self.scans} | points {self.ply.count:,} | dropped {self.dropped} | rate-skipped {self.skipped} | queued {len(self.pending)}')
    def finish(self):
        self.dropped+=len(self.pending); self.pending.clear()
        self.ply.close()
        print(f'Saved {self.path} ({self.ply.count:,} points, {self.scans} scans, {self.dropped} dropped).',flush=True)


def main(args=None):
    rclpy.init(args=args); node=None
    try:
        node=LeanMapper(); rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):
        pass
    finally:
        if node is not None:
            try: node.finish()
            finally: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
