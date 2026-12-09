#!/usr/bin/env python3
"""ROS 2 ZED causal IMU-filtered live mapper and raw recorder.
Run with existing ROS environment sourced. Ctrl-C finalizes live PLY and CSVs.
"""
import csv
import bisect
from collections import deque
import traceback
import logging
from scipy.spatial.transform import Rotation
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from sensor_msgs.msg import PointCloud2, Imu, CameraInfo
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener, TransformException

DEFAULTS = dict(
    zed_node='/zed/zed_node', cloud_topic='/zed/zed_node/point_cloud/cloud_registered',
    odom_topic='/zed/zed_node/odom', pose_topic='/zed/zed_node/pose',
    imu_topic='/zed/zed_node/imu/data', wheel_odom_topic='/osr/odom',
    odom_frame='odom', map_frame='map', save_dir='', image_stride=2,
    max_rate_hz=15.0, queue_size=32, tf_timeout=0.8,
    min_distance=0.0, max_distance=0.0, export_csv=False,
    map_min_distance=0.3048, map_max_distance=0.0, map_voxel=0.03,
    imu_highpass_hz=0.000059, imu_weight=1.0, pose_translation_weight=0.0,
    rotation_gate_deg=5.0, max_speed=1.5, flat_motion=True, live_voxel=0.05,
    live_max_range=5.0, live_snapshot_seconds=10.0, imu_wait_seconds=0.25,
    map_batch_scans=16, post_max_range=5.0, post_voxel=0.04,
    post_gain=0.5, post_threshold=0.035, post_baseline=True,
    record_svo=False, svo_compression=5, record_bag=False,
    bag_stereo=False, bag_storage='sqlite3',
    left_info_topic='/zed/zed_node/left/color/rect/camera_info',
    right_info_topic='/zed/zed_node/right/color/rect/camera_info',
    left_info_legacy='/zed/zed_node/left/camera_info',
    right_info_legacy='/zed/zed_node/right/camera_info')

PF = {1:'i1',2:'u1',3:'i2',4:'u2',5:'i4',6:'u4',7:'f4',8:'f8'}
POSE = ['x_m','y_m','z_m','qx','qy','qz','qw']
STAMP = ['stamp_sec','stamp_nanosec']

def stamp(msg):
    return (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))

def pose_values(p):
    return [p.position.x,p.position.y,p.position.z,p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]

def transform_values(t):
    return [t.translation.x,t.translation.y,t.translation.z,t.rotation.x,t.rotation.y,t.rotation.z,t.rotation.w]

def unpack_cloud(msg, stride=1, min_dist=0., max_dist=0.):
    """Preserve organized geometry, pixel positions and invalid-point mask."""
    fields = {f.name:f for f in msg.fields}
    color = next((k for k in ('rgb','rgba') if k in fields),None)
    if color is None: raise ValueError('Cloud has no rgb/rgba field')
    endian = '>' if msg.is_bigendian else '<'
    names = ['x','y','z',color]
    formats = [endian+PF[fields[k].datatype] for k in names]
    if fields[color].datatype == 7: formats[-1] = endian+'u4'  # bit pattern, not numeric cast
    dt = np.dtype(dict(names=names,formats=formats,offsets=[fields[k].offset for k in names],itemsize=msg.point_step))
    view = np.ndarray((msg.height,msg.width),dtype=dt,buffer=msg.data,strides=(msg.row_step,msg.point_step))[::stride,::stride]
    xyz = np.stack([view[k] for k in ('x','y','z')],axis=-1).astype(np.float32)
    packed = view[color].astype(np.uint32)
    rgb = np.stack([(packed>>16)&255,(packed>>8)&255,packed&255],axis=-1).astype(np.uint8)
    valid = np.isfinite(xyz).all(axis=-1)
    if min_dist>0 or max_dist>0:
        d = np.linalg.norm(xyz,axis=-1)
        if min_dist>0: valid &= d>=min_dist
        if max_dist>0: valid &= d<=max_dist
    return xyz,rgb,valid


def pose_matrix(pose):
    p = np.asarray(pose, dtype=np.float64)
    if p.shape != (7,) or not np.isfinite(p).all():
        raise ValueError('Invalid map pose')
    norm = np.linalg.norm(p[3:])
    if norm < 1e-12:
        raise ValueError('Invalid quaternion')
    x,y,z,w = p[3:] / norm
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return R, p[:3]


def voxel_reduce(keys, sums, counts):
    # Sort and aggregate in compiled NumPy; retain weighted means across batches.
    if not len(keys):
        return keys, sums, counts
    order = np.lexsort((keys[:,2], keys[:,1], keys[:,0]))
    keys, sums, counts = keys[order], sums[order], counts[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1))]
    return keys[starts], np.add.reduceat(sums, starts, axis=0), np.add.reduceat(counts, starts)


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))

class GyroHistory:
    """Causal high-pass on gravity-aligned angular velocity; trapezoidal integration."""
    def __init__(self, cutoff):
        self.cutoff=cutoff; self.samples=deque(); self.last=None; self.bias=0.; self.angle=0.; self.raw=0.
    def add(self,t,q,w):
        if not np.isfinite(q).all() or not np.isfinite(w).all():return
        r=Rotation.from_quat(q); g=float(r.apply(w)[2]); tilt=Rotation.from_euler('z',-r.as_euler('xyz')[2])*r
        if self.last is not None and t<=self.last[0]: return
        if self.last is None: self.bias=g
        else:
            dt=t-self.last[0]; a=np.exp(-2*np.pi*self.cutoff*dt)
            self.bias=a*self.bias+(1-a)*g
        v=g-self.bias if self.cutoff>0 else g
        if self.last is not None:
            dt=t-self.last[0]
            if dt<=0.25:
                self.angle+=0.5*(self.last[1]+v)*dt; self.raw+=0.5*(self.last[2]+g)*dt
        self.last=(t,v,g); self.samples.append((t,self.angle,self.raw,tilt))
        while len(self.samples)>2 and self.samples[1][0]<t-60: self.samples.popleft()
    def at(self,t):
        if not self.samples or t<self.samples[0][0] or t>self.samples[-1][0]: return None
        a=list(self.samples); k=bisect.bisect_left([x[0] for x in a],t)
        if k==0 or a[k][0]==t: return a[k][1:]
        l,r=a[k-1],a[k]; u=(t-l[0])/(r[0]-l[0]); tilt=l[3]*Rotation.from_rotvec((l[3].inv()*r[3]).as_rotvec()*u)
        return l[1]+u*(r[1]-l[1]),l[2]+u*(r[2]-l[2]),tilt

class LiveMap:
    """Local downsampled chunks plus pose history. Snapshot PLY is atomically replaced."""
    dtype=np.dtype([(k,'<f4') for k in ('x','y','z')]+[(k,'u1') for k in ('red','green','blue')])
    def __init__(self,folder,cfg):
        self.folder=folder; self.cfg=cfg; self.chunks=folder/'live_chunks'; self.chunks.mkdir()
        self.records=[]; self.body=folder/'live_vertices.bin'; self.last_snapshot=0.; self.n=0
        self.prev=None; self.yaw=0.; self.pos=None; self.distance=0.; self.last_map_transform=None
        self.close_requested=False; self.closures=0
    def add(self,i,t,xyz,rgb,valid,od,mp,imu,extr):
        if od is None or imu is None or extr is None: return None
        R=Rotation.from_quat(od[3:]); p=np.asarray(od[:3]); ga,raw,tilt=imu
        M=Rotation.from_quat(mp[3:]) if mp is not None else None; m=np.asarray(mp[:3]) if mp is not None else None
        er,et=extr
        # od/mp are camera body poses, not cloud poses. Static body<-cloud TF applied below.
        if self.prev is None:
            self.yaw=R.as_euler('xyz')[2]; self.pos=p.copy(); self.start_yaw=self.yaw
        else:
            t0,R0,p0,M0,m0,g0,raw0=self.prev; dt=t-t0
            if dt<=0:return None
            gi=ga-g0; instant=raw-raw0; local=R0.inv().apply(p-p0)
            gate=np.deg2rad(self.cfg['rotation_gate_deg']); lim=self.cfg['max_speed']*dt+.035
            dy=wrap(R.as_euler('xyz')[2]-R0.as_euler('xyz')[2]); good=dt<.5 and np.linalg.norm(local)<=lim and abs(wrap(dy-instant))<=gate
            if not good:local=np.zeros(3)
            visual=dy if good else gi
            if M is not None and M0 is not None:
                ml=M0.inv().apply(m-m0); md=wrap(M.as_euler('xyz')[2]-M0.as_euler('xyz')[2])
                if dt<.5 and np.linalg.norm(ml)<=lim and abs(wrap(md-instant))<=gate and (not good or np.linalg.norm(ml-local)<.12):
                    w=self.cfg['pose_translation_weight']; local=(1-w)*local+w*ml; visual=md
            inc=(Rotation.from_euler('z',self.yaw)*self.prev_tilt).apply(local)
            if self.cfg['flat_motion']:inc[2]=0
            self.pos+=inc; self.distance+=np.linalg.norm(local)
            self.yaw+=gi+(1-self.cfg['imu_weight'])*wrap(visual-gi)
        self.prev=(t,R,p,M,m,ga,raw); self.prev_tilt=tilt
        rot=Rotation.from_euler('z',self.yaw)*tilt
        cr=rot*er; cp=self.pos+rot.apply(et)
        p=xyz[valid]; c=rgb[valid]; d=np.linalg.norm(p,axis=1); keep=np.isfinite(p).all(axis=1)&(d>=self.cfg['map_min_distance'])&(d<=self.cfg['live_max_range']); p=p[keep]; c=c[keep]
        if len(p):
            _,v,n=voxel_reduce(np.floor(p/self.cfg['live_voxel']).astype(np.int64),np.column_stack((p,c)),np.ones(len(p),np.int64)); v=v/n[:,None]; p=v[:,:3].astype(np.float32); c=np.rint(v[:,3:]).astype(np.uint8)
        chunk=self.chunks/f'{i:08d}.npz'; np.savez(chunk,p=p,c=c)
        self.records.append(dict(i=i,t=t,p=cp.copy(),q=cr.as_quat(),distance=self.distance,yaw=self.yaw,chunk=chunk))
        self.append(self.records[-1]); return self.records[-1]
    def append(self,r):
        with np.load(r['chunk']) as z: p=z['p']; c=z['c']
        p=Rotation.from_quat(r['q']).apply(p)+r['p']; v=np.empty(len(p),self.dtype)
        for j,k in enumerate(('x','y','z')):v[k]=p[:,j]
        for j,k in enumerate(('red','green','blue')):v[k]=c[:,j]
        with self.body.open('ab') as f:v.tofile(f)
        self.n+=len(v)
    def snapshot(self,force=False):
        if not self.n or (not force and time.monotonic()-self.last_snapshot<self.cfg['live_snapshot_seconds']):return
        dest=self.folder/'live_map.ply'; tmp=dest.with_suffix('.tmp')
        header=f'ply\nformat binary_little_endian 1.0\nelement vertex {self.n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'
        with tmp.open('wb') as f, self.body.open('rb') as b:f.write(header.encode());shutil.copyfileobj(b,f,1024*1024)
        os.replace(tmp,dest); self.last_snapshot=time.monotonic()
    def close_loop(self):
        # User explicitly confirms same position AND heading as first saved scan.
        if len(self.records)<2:return
        a,b=self.records[0],self.records[-1]; gap=b['p']-a['p']; err=wrap(b['yaw']-a['yaw']); length=b['distance']-a['distance']
        if length<1:return
        # Rotate successive scan displacement by distributed yaw correction, then distribute remaining XY error.
        prev=a['p'].copy(); new=prev.copy(); positions=[new.copy()]; fractions=[0.]
        for r in self.records[1:]:
            f=(r['distance']-a['distance'])/length; old=r['p'].copy(); new=new+Rotation.from_euler('z',-f*err).apply(old-prev); prev=old; positions.append(new.copy());fractions.append(f)
        residual=positions[-1]-positions[0]
        for r,p,f in zip(self.records,positions,fractions):
            r['p']=p-f*residual*np.array([1,1,0]); r['q']=(Rotation.from_euler('z',-f*err)*Rotation.from_quat(r['q'])).as_quat();r['yaw']-=f*err
        last=self.records[-1]; self.yaw-=err; self.pos=last['p']-(Rotation.from_euler('z',self.yaw)*self.prev_tilt).apply(self.last_offset)
        self.body.unlink(missing_ok=True);self.n=0
        for r in self.records:self.append(r)
        self.closures+=1;self.snapshot(True)
    def trajectory(self):
        dest=self.folder/'corrected_trajectory.csv';tmp=dest.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['scan_id','stamp_sec','stamp_nanosec',*POSE,'yaw_rad','distance_m'])
            for r in self.records:
                ns=round(r['t']*1e9);st=r.get('stamp',(ns//10**9,ns%10**9));w.writerow([r['i'],*st,*r['p'],*r['q'],r['yaw'],r['distance']])
        os.replace(tmp,dest)

class Recorder(Node):
    def __init__(self):
        super().__init__('zed_mapper')
        self.cfg={k:self.declare_parameter(k,v).value for k,v in DEFAULTS.items()}
        c=self.cfg
        if not (0<=c['imu_weight']<=1 and 0<=c['pose_translation_weight']<=1 and c['imu_highpass_hz']>=0 and c['live_voxel']>0 and c['live_max_range']>0 and c['live_snapshot_seconds']>0):raise ValueError('Invalid live mapping parameters')
        if c['image_stride']<1 or c['queue_size']<1: raise ValueError('stride and queue_size must be positive')
        base=Path(c['save_dir'] or Path(__file__).resolve().parent/'maps').expanduser().resolve()
        self.folder=base/datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
        self.folder.mkdir(parents=True,exist_ok=False); (self.folder/'scans').mkdir()
        self.lock=threading.RLock(); self.error_lock=threading.Lock(); self.files={}; self.writers={}; self.counts={}; self.calibration={}
        self.accepting=True; self.closed=False; self.svo_started=False; self.bag=None; self.bag_log=None
        self.meta={'started_at':datetime.now().astimezone().isoformat(),'parameters':c,'format_version':1,
                   'units':'meters','quaternion_order':'xyzw','scan_coordinates':'original PointCloud2 header frame; no pose correction',
                   'trajectory':'exact cloud-time TF, missing values blank; transforms target frame <- cloud frame',
                   'svo_status':'not started','bag_status':'not started','complete':False,
                   'map_status':'pending','map_pose_source':'native timestamped map<-cloud TF; direct pose topic also logged'}
        self._csv('trajectory', ['scan_id',*STAMP,'frame_id','file','valid_points','odom_tf_ok','map_tf_ok']+[p+k for p in ('odom_','map_') for k in POSE])
        self._csv('odom', STAMP+['frame_id','child_frame_id']+POSE+['vx','vy','vz','wx','wy','wz']+[f'pose_cov_{i}' for i in range(36)]+[f'twist_cov_{i}' for i in range(36)])
        self._csv('wheel_odom', STAMP+['frame_id','child_frame_id']+POSE+['vx','vy','vz','wx','wy','wz']+[f'pose_cov_{i}' for i in range(36)]+[f'twist_cov_{i}' for i in range(36)])
        self._csv('pose',STAMP+['frame_id']+POSE)
        self._csv('imu',STAMP+['frame_id','qx','qy','qz','qw','wx','wy','wz','ax','ay','az']+[f'{p}_cov_{i}' for p in ('orientation','angular','linear') for i in range(9)])
        if c['export_csv']: self._csv('local_points',['scan_id',*STAMP,'row','col','x_m','y_m','z_m','red','green','blue'])
        self.gyro=GyroHistory(c['imu_highpass_hz']); self.sensor_lock=threading.Lock(); self.odom_child=None; self.imu_frame=None
        self.live=LiveMap(self.folder,c); self.close_event=threading.Event(); self._csv('area_tracking',STAMP+['tx','ty','tz','qx','qy','qz','qw'])
        self.buffer=Buffer(cache_time=Duration(seconds=30.0)); self.listener=TransformListener(self.buffer,self,spin_thread=False)
        self.q=queue.Queue(maxsize=int(c['queue_size'])); self.seq=0; self.last_cloud_ns=None
        self.received=0; self.dropped=0; self.throttled=0; self.errors=0; self.saved=0; self.missing_odom=0; self.missing_map=0
        self.subs=[]; group=ReentrantCallbackGroup()
        def sub(typ,topic,cb):
            if topic: self.subs.append(self.create_subscription(typ,topic,cb,qos_profile_sensor_data,callback_group=group))
        self.enqueue_lock=threading.Lock()
        self.cloud_group=MutuallyExclusiveCallbackGroup()
        self.subs.append(self.create_subscription(PointCloud2,c['cloud_topic'],self.cloud_cb,qos_profile_sensor_data,callback_group=self.cloud_group))
        sub(Odometry,c['odom_topic'],lambda m:self.odom_cb('odom',m))
        sub(Odometry,c['wheel_odom_topic'],lambda m:self.odom_cb('wheel_odom',m))
        sub(PoseStamped,c['pose_topic'],self.pose_cb)
        sub(Imu,c['imu_topic'],self.imu_cb)
        for topic in set(c[k] for k in ('left_info_topic','right_info_topic','left_info_legacy','right_info_legacy')):
            sub(CameraInfo,topic,lambda m,t=topic:self.info_cb(t,m))
        self.loop_srv=self.create_service(Trigger,'~/close_loop',self.loop_cb,callback_group=group)
        self.srv=self.create_service(Trigger,'~/save',self.save_cb,callback_group=group)
        self.timer=self.create_timer(5.,self.status)
        self.worker=threading.Thread(target=self.write_scans,name='scan_writer',daemon=False); self.worker.start()
        (self.folder/"errors.log").touch()
        self.snapshot()
        self.get_logger().info(f'Recording directory: {self.folder}')

    def error_event(self,stage,scan_id,st,message,detail=""):
        with self.error_lock:
            with (self.folder/"errors.log").open("a") as f:
                f.write(json.dumps(dict(time=datetime.now().astimezone().isoformat(),stage=stage,scan_id=scan_id,stamp=st,message=str(message),traceback=detail))+"\n")

    def _csv(self,name,header):
        f=open(self.folder/(name+'.csv'),'w',newline='',buffering=1024*1024)
        self.files[name]=f; self.writers[name]=csv.writer(f); self.writers[name].writerow(header); self.counts[name]=0

    def row(self,name,values):
        with self.lock:
            if self.closed: return
            self.writers[name].writerow(values); self.counts[name]+=1

    def odom_cb(self,name,m):
        if not self.accepting: return
        if name=='odom': self.odom_child=m.child_frame_id
        v,w=m.twist.twist.linear,m.twist.twist.angular
        self.row(name,[*stamp(m),m.header.frame_id,m.child_frame_id,*pose_values(m.pose.pose),v.x,v.y,v.z,w.x,w.y,w.z,*m.pose.covariance,*m.twist.covariance])

    def pose_cb(self,m):
        if self.accepting: self.row('pose',[*stamp(m),m.header.frame_id,*pose_values(m.pose)])

    def imu_cb(self,m):
        if not self.accepting:return
        q,w,a=m.orientation,m.angular_velocity,m.linear_acceleration
        try:
            with self.sensor_lock:
                self.imu_frame=m.header.frame_id
                self.gyro.add(m.header.stamp.sec+m.header.stamp.nanosec*1e-9,[q.x,q.y,q.z,q.w],[w.x,w.y,w.z])
        except ValueError:pass
        self.row('imu',[*stamp(m),m.header.frame_id,q.x,q.y,q.z,q.w,w.x,w.y,w.z,a.x,a.y,a.z,*m.orientation_covariance,*m.angular_velocity_covariance,*m.linear_acceleration_covariance])

    def info_cb(self,topic,m):
        with self.lock:
            if topic in self.calibration:return
            self.calibration[topic]=dict(frame_id=m.header.frame_id,width=m.width,height=m.height,distortion_model=m.distortion_model,d=list(m.d),k=list(m.k),r=list(m.r),p=list(m.p),binning_x=m.binning_x,binning_y=m.binning_y)

    def cloud_cb(self,m):
        with self.lock:
            if not self.accepting:return
            self.received+=1
            s,n=stamp(m); ns=s*1000000000+n; rate=self.cfg['max_rate_hz']
            if rate>0 and self.last_cloud_ns is not None and 0<=ns-self.last_cloud_ns<0.90e9/rate:
                self.throttled+=1;return
            self.last_cloud_ns=ns; self.seq+=1
            i=self.seq
        # Backpressure instead of silently discarding an accepted scan.
        with self.enqueue_lock:
            if not self.accepting:
                self.dropped+=1; self.error_event("shutdown_queue",i,stamp(m),"Scan not enqueued during shutdown"); return
            self.q.put((i,m))

    def get_tfs(self,m):
        targets=(self.cfg['odom_frame'],self.cfg['map_frame']); result=[None,None]
        deadline=time.monotonic()+float(self.cfg['tf_timeout'])
        while True:
            for i,target in enumerate(targets):
                if result[i] is not None:continue
                try:result[i]=transform_values(self.buffer.lookup_transform(target,m.header.frame_id,Time.from_msg(m.header.stamp),timeout=Duration(seconds=0.)).transform)
                except TransformException:pass
            if all(x is not None for x in result) or time.monotonic()>=deadline: return result
            time.sleep(.005)

    def write_scans(self):
        c=self.cfg
        while True:
            item=self.q.get()
            if item is None:self.q.task_done();return
            i,m=item
            try:
                xyz,rgb,valid=unpack_cloud(m,int(c['image_stride']),c['min_distance'],c['max_distance'])
                od,mp=self.get_tfs(m); s,n=stamp(m); name=f'scans/scan_{i:08d}.npz'
                dest=self.folder/name; tmp=dest.with_suffix('.tmp')
                with open(tmp,'wb') as f:
                    np.savez(f,xyz=xyz,rgb=rgb,valid=valid,scan_id=i,stamp_sec=s,stamp_nanosec=n,frame_id=m.header.frame_id,image_stride=c['image_stride'],original_height=m.height,original_width=m.width,odom_pose=np.array(od if od is not None else [np.nan]*7),map_pose=np.array(mp if mp is not None else [np.nan]*7))
                os.replace(tmp,dest)
                if c['export_csv']:
                    rr,cc=np.nonzero(valid); p=xyz[valid]; col=rgb[valid]; stride=int(c['image_stride'])
                    with self.lock:
                        self.writers['local_points'].writerows((i,s,n,int(r)*stride,int(k)*stride,*a.tolist(),*b.tolist()) for r,k,a,b in zip(rr,cc,p,col));self.counts['local_points']+=len(p)
                self.row('trajectory',[i,s,n,m.header.frame_id,name,int(valid.sum()),int(od is not None),int(mp is not None),*(od if od is not None else ['']*7),*(mp if mp is not None else ['']*7)])
                self.saved+=1;self.missing_odom+=od is None;self.missing_map+=mp is None
                try:self.live_scan(i,m,xyz,rgb,valid,od,mp)
                except Exception as e:self.error_event('live_map',i,(s,n),e,traceback.format_exc())
                if od is None or mp is None:self.error_event("tf",i,(s,n),f"Missing TF: odom={od is None}, map={mp is None}")
            except Exception as e:
                self.errors+=1;self.error_event("record",i,stamp(m),e,traceback.format_exc());print(f'[recorder] scan {i} failed: {e}',flush=True)
            finally:self.q.task_done()

    def live_scan(self,i,m,xyz,rgb,valid,od,mp):
        st=stamp(m); t=st[0]+st[1]*1e-9; child=self.odom_child
        if not child or od is None:return
        tf=Time.from_msg(m.header.stamp)
        ext=transform_values(self.buffer.lookup_transform(child,m.header.frame_id,tf,timeout=Duration(seconds=0.)).transform)
        er=Rotation.from_quat(ext[3:]); et=np.array(ext[:3]); self.live.last_offset=et
        def body(p):
            if p is None:return None
            r=Rotation.from_quat(p[3:])*er.inv(); return np.r_[np.asarray(p[:3])-r.apply(et),r.as_quat()]
        deadline=time.monotonic()+self.cfg['imu_wait_seconds']
        while True:
            with self.sensor_lock: im=self.gyro.at(t)
            if im is not None or time.monotonic()>=deadline:break
            time.sleep(.005)
        if im is None:
            self.error_event('live_imu',i,st,'No bracketed IMU samples');return
        if self.imu_frame and self.imu_frame!=child:
            itf=self.buffer.lookup_transform(self.imu_frame,child,tf,timeout=Duration(seconds=0.)).transform.rotation
            ga,raw,tilt=im; ir=tilt*Rotation.from_quat([itf.x,itf.y,itf.z,itf.w]); im=(ga,raw,Rotation.from_euler('z',-ir.as_euler('xyz')[2])*ir)
        if mp is not None:
            rr=Rotation.from_quat(mp[3:])*Rotation.from_quat(od[3:]).inv(); tt=np.asarray(mp[:3])-rr.apply(od[:3]);self.row('area_tracking',[*st,*tt,*rr.as_quat()])
        r=self.live.add(i,t,xyz,rgb,valid,body(od),body(mp),im,(er,et))
        if r is None:return
        r['stamp']=st
        if self.close_event.is_set():self.close_event.clear();self.live.close_loop()
        old=self.live.last_snapshot;self.live.snapshot()
        if self.live.last_snapshot!=old:self.live.trajectory()

    def loop_cb(self,req,res):
        self.close_event.set();res.success=True;res.message='Closure queued for next valid scan. Only use at first scan position AND heading.';return res

    def cli_service(self,service,typ,request=None,timeout=20):
        cmd=['ros2','service','call',service,typ]
        if request is not None:cmd.append(json.dumps(request))
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
            output=p.stdout+'\n'+p.stderr
            return p.returncode==0 and bool(re.search(r'success\s*[:=]\s*true',output,re.I)),output.strip()
        except (OSError,subprocess.TimeoutExpired) as e:return False,str(e)

    def start_external(self):
        self.meta['svo_status']='disabled'; self.meta['bag_status']='disabled'
        self.snapshot()

    def snapshot(self):
        with self.lock:
            if self.closed: return
            for f in self.files.values():f.flush()
            self.meta.update(counts=dict(self.counts),clouds_received=self.received,scans_saved=self.saved,queue_dropped=self.dropped,rate_skipped=self.throttled,scan_errors=self.errors,missing_odom_tf=self.missing_odom,missing_map_tf=self.missing_map)
            if self.bag is not None and self.bag.poll() is not None and not self.meta['complete']:
                self.meta['bag_status']=f'exited {self.bag.returncode}'
            for name,obj in [('metadata',self.meta),('calibration',self.calibration)]:
                path=self.folder/(name+'.json');tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,path)

    def status(self):
        self.snapshot();self.get_logger().info(f'Saved {self.saved} scans | queue {self.q.qsize()} | dropped {self.dropped} | odom {self.counts["odom"]} | missing TF odom/map {self.missing_odom}/{self.missing_map} | IMU {self.counts["imu"]}')

    def save_cb(self,req,res):
        self.snapshot();res.success=True;res.message=str(self.folder);return res

    def finish(self):
        with self.lock:self.accepting=False
        self.timer.cancel()
        print(f"[DRAIN] Recording stopped; saving {self.q.qsize()} queued scans. DO NOT terminate.",flush=True)
        with self.enqueue_lock:self.q.put(None)
        self.worker.join()
        try:
            self.live.snapshot(True);self.live.trajectory()
            self.meta['map_status']='saved' if self.live.n else 'no valid live scans'
            self.meta['map_export']=dict(file='live_map.ply',vertices=self.live.n,scans=len(self.live.records),manual_closures=self.live.closures)
            self.meta['map_pose_source']='causal filtered IMU plus gated local ZED motion'
        except Exception as e:
            self.meta['map_status']='failed: '+str(e);self.error_event('live_finish',None,None,e,traceback.format_exc())
        with self.lock:
            self.meta['complete']=True;self.meta['finished_at']=datetime.now().astimezone().isoformat();self.snapshot();self.closed=True
            for f in self.files.values():f.close()
        print(f'Recording saved: {self.folder}',flush=True)


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO); node=Recorder(); ex=MultiThreadedExecutor(num_threads=4);ex.add_node(node)
    # Separate spin thread lets TF and sensor callbacks run while CLI starts SVO/bag.
    def spin():
        try:ex.spin()
        except (KeyboardInterrupt,ExternalShutdownException):pass
    thread=threading.Thread(target=spin,daemon=True);thread.start()
    try:
        node.start_external()
        while rclpy.ok() and thread.is_alive():time.sleep(.2)
    except KeyboardInterrupt:pass
    finally:
        signal.signal(signal.SIGINT,lambda *_:print("[POST] Still finalizing; please wait for Recording saved.",flush=True))
        node.finish();ex.shutdown();thread.join(timeout=3);node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__':main()
