#!/usr/bin/env python3
"""CUDA-accelerated streaming ZED RGB-D ORB/PnP SLAM, no intermediate image files or ORB-SLAM3 build."""
import argparse, csv, json, time
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


class CudaORB:
    def __init__(self, a):
        self.orb = cv2.cuda.ORB_create(nfeatures=a.features, fastThreshold=7,
                                       nlevels=6, edgeThreshold=19, patchSize=31)
        self.matcher = cv2.cuda.DescriptorMatcher_createBFMatcher(cv2.NORM_HAMMING)
        self.image = cv2.cuda_GpuMat()
        self.mask = cv2.cuda_GpuMat()

    def extract(self, gray, mask):
        self.image.upload(gray)
        self.mask.upload(mask)
        kp, desc = self.orb.detectAndComputeAsync(self.image, self.mask)
        if desc is None or desc.empty():
            return [], None
        return self.orb.convert(kp), desc.download()

    def store(self, desc):
        gpu = cv2.cuda_GpuMat()
        gpu.upload(np.ascontiguousarray(desc))
        return gpu


def features(bgr,z,K,orb,a):
    h,w=z.shape
    lo=int(w*(1-a.center_width)/2); hi=int(w*(1+a.center_width)/2); bottom=int(h*(1-a.bottom_mask))
    # Detect only inside ROI, with a margin at the crop boundary. Keep full-image coordinates.
    d=z[:bottom,lo:hi]; gray=cv2.cvtColor(bgr[:bottom,lo:hi],cv2.COLOR_BGR2GRAY)
    mask=(np.isfinite(d)&(d>=a.min_range)&(d<=a.max_range)).astype(np.uint8)*255
    mask=cv2.erode(mask,np.ones((5,5),np.uint8))
    kp,desc=orb.extract(gray,mask)
    if desc is None:return np.empty((0,2)),np.empty((0,3)),None,orb.matcher
    uv=np.array([k.pt for k in kp],np.float32); uv[:,0]+=lo
    ij=np.rint(uv).astype(int); ij[:,0]=np.clip(ij[:,0],0,w-1); ij[:,1]=np.clip(ij[:,1],0,h-1)
    depth=z[ij[:,1],ij[:,0]]; xyz=np.column_stack(((uv[:,0]-K[0,2])*depth/K[0,0],(uv[:,1]-K[1,2])*depth/K[1,1],depth))
    good=np.isfinite(xyz).all(1)&(depth>=a.min_range)&(depth<=a.max_range)
    return uv[good],xyz[good].astype(np.float32),orb.store(desc[good]) if good.any() else None,orb.matcher


def estimate(a,b,K,min_inliers=15,strict=False):
    if min(len(a[0]),len(b[0]))<min_inliers:return None
    bf=a[3]
    pairs=[(m.queryIdx,m.trainIdx,m.distance) for pair in bf.knnMatch(a[2],b[2],k=2) if len(pair)==2 for m,n in [pair] if m.distance<.78*n.distance]
    if len(pairs)<min_inliers:return None
    # Unique target descriptor, cheapest match first; reverse match only for loops.
    used=set(); unique=[]
    for i,j,d in sorted(pairs,key=lambda p:p[2]):
        if j not in used:used.add(j); unique.append((i,j))
    if strict:
        rev={m.queryIdx:m.trainIdx for pair in bf.knnMatch(b[2],a[2],k=2) if len(pair)==2 for m,n in [pair] if m.distance<.78*n.distance}
        unique=[(i,j) for i,j in unique if rev.get(j)==i]
    if len(unique)<min_inliers:return None
    i,j=np.array(unique).T; obj=a[1][i]; uv=b[0][j]
    ok,r,t,inl=cv2.solvePnPRansac(obj,uv,K,None,iterationsCount=120 if strict else 60,reprojectionError=2.5,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl)<min_inliers:return None
    ix=inl.ravel(); R=cv2.Rodrigues(r)[0]; pred=obj[ix]@R.T+t.ravel(); actual=b[1][j[ix]]
    ix=ix[np.linalg.norm(pred-actual,axis=1)<(.08+.03*actual[:,2]**2)]
    if len(ix)<min_inliers or len(ix)/len(unique)<(.45 if strict else .25) or np.min(np.std(uv[ix],axis=0))<6:return None
    r,t=cv2.solvePnPRefineLM(obj[ix],uv[ix],K,None,r,t); R=cv2.Rodrigues(r)[0]
    T=np.eye(4); T[:3,:3]=R.T; T[:3,3]=-R.T@t.ravel()
    return T,len(ix)


def graph_opt(poses,edges):
    if len(poses)<2:return poses
    def unpack(v):
        T=np.repeat(np.eye(4)[None],len(poses),axis=0); T[1:,:3,:3]=Rotation.from_rotvec(v.reshape(-1,6)[:,:3]).as_matrix(); T[1:,:3,3]=v.reshape(-1,6)[:,3:]; return T
    x=np.column_stack((Rotation.from_matrix(poses[1:,:3,:3]).as_rotvec(),poses[1:,:3,3])).ravel()
    I=np.array([e[0] for e in edges]); J=np.array([e[1] for e in edges]); M=np.array([e[2] for e in edges]); w=np.array([e[3] for e in edges])
    def residual(v):
        T=unpack(v); Ri=T[I,:3,:3]; Rj=T[J,:3,:3]; Rt=Ri.transpose(0,2,1); Rm=M[:,:3,:3].transpose(0,2,1)
        rot=Rotation.from_matrix(Rm@Rt@Rj).as_rotvec(); dp=(Rt@(T[J,:3,3]-T[I,:3,3])[...,None])[...,0]-M[:,:3,3]
        return (np.column_stack((rot/.035,dp/.05))*w[:,None]).ravel()
    S=lil_matrix((len(edges)*6,len(x)),dtype=int)
    for k,(i,j,_,_) in enumerate(edges):
        for n in (i,j):
            if n:S[k*6:k*6+6,(n-1)*6:n*6]=1
    result=least_squares(residual,x,jac_sparsity=S.tocsr(),loss='soft_l1',f_scale=2,max_nfev=35)
    print('Pose graph:',result.message,flush=True)
    return unpack(result.x)



def sample_cloud(bgr,z,K,a):
    step=a.point_stride; d=z[::step,::step]; y,x=np.indices(d.shape,dtype=np.float32); x*=step;y*=step
    p=np.stack(((x-K[0,2])*d/K[0,0],(y-K[1,2])*d/K[1,1],d),axis=-1)
    r2=np.sum(p*p,axis=-1); good=np.isfinite(r2)&(d>0)&(r2>=a.min_range**2)&(r2<=a.max_range**2)
    return p[good],bgr[::step,::step,::-1][good].copy()


def fuse(out,poses,clouds,a):
    # Batch vectorized voxel grouping, no Python loop per point or per voxel.
    ps=[];cs=[]
    for i,(p,c) in clouds.items():
        q=p@poses[i,:3,:3].T+poses[i,:3,3]; ps.append(q[:,[2,0,1]]*np.array([1,-1,-1]));cs.append(c)
    if not ps:raise RuntimeError('No mapped points')
    p=np.concatenate(ps); c=np.concatenate(cs); keys=np.floor(p/a.voxel).astype(np.int64)
    _,inv=np.unique(keys,axis=0,return_inverse=True); inv=inv.ravel(); counts=np.bincount(inv)
    arr=np.column_stack([np.bincount(inv,weights=v)/counts for v in (*p.T,*c.T)])
    data=np.empty(len(arr),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    for i,k in enumerate(data.dtype.names):data[k]=arr[:,i] if i<3 else np.clip(np.rint(arr[:,i]),0,255)
    with (out/'orb_custom.ply').open('wb') as f:
        f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'.encode());data.tofile(f)
    print(f'Saved {len(data):,} voxels from {len(clouds)} frames')


def run(a,out):
    import pyzed.sl as sl
    cam=sl.Camera(); init=sl.InitParameters();init.set_from_svo_file(str(a.svo));init.svo_real_time_mode=False
    init.coordinate_units=sl.UNIT.METER;init.coordinate_system=sl.COORDINATE_SYSTEM.IMAGE
    init.depth_mode=getattr(sl.DEPTH_MODE,a.depth_mode);init.depth_minimum_distance=.15;init.depth_maximum_distance=a.max_range
    status=cam.open(init)
    if status!=sl.ERROR_CODE.SUCCESS:raise RuntimeError(str(status))
    poses=[]; feats=[]; times=[]; edges=[]; clouds={}; anchors=[]; failures=0; loops=0; n=0; processed=0; t0=None; start=time.monotonic()
    try:
        info=cam.get_camera_information().camera_configuration; res=info.resolution; w=min(a.width,res.width);h=round(res.height*w/res.width); resolution=sl.Resolution(w,h)
        c=info.calibration_parameters.left_cam; sx=w/res.width;sy=h/res.height
        K=np.array([[c.fx*sx,0,(c.cx+.5)*sx-.5],[0,c.fy*sy,(c.cy+.5)*sy-.5],[0,0,1.]])
        (out/'intrinsics.json').write_text(json.dumps(dict(fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2],width=w,height=h),indent=2))
        if cv2.cuda.getCudaEnabledDeviceCount() < 1:
            raise RuntimeError('No CUDA-enabled OpenCV device found')
        orb=CudaORB(a)
        print('CUDA ORB and CUDA Hamming matcher enabled',flush=True)
        im=sl.Mat();dep=sl.Mat();runtime=sl.RuntimeParameters()
        with (out/'tracking.csv').open('w',newline='') as f:
            wr=csv.writer(f);wr.writerow(['frame','timestamp_s','tracked','features','inliers','loop_edges'])
            while True:
                # Skip SVO positions before grab so skipped frames do not need depth computation.
                if n and a.stride>1:cam.set_svo_position(n)
                status=cam.grab(runtime)
                if status==sl.ERROR_CODE.END_OF_SVOFILE_REACHED:break
                if status!=sl.ERROR_CODE.SUCCESS:raise RuntimeError('Grab: '+str(status))
                frame=n;n+=a.stride;processed+=1
                if cam.retrieve_image(im,sl.VIEW.LEFT,sl.MEM.CPU,resolution)!=sl.ERROR_CODE.SUCCESS or cam.retrieve_measure(dep,sl.MEASURE.DEPTH,sl.MEM.CPU,resolution)!=sl.ERROR_CODE.SUCCESS:continue
                rgb=cv2.cvtColor(im.get_data(),cv2.COLOR_BGRA2BGR);z=dep.get_data().reshape(h,w)
                stamp=cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds();t0=stamp if t0 is None else t0;t=(stamp-t0)*1e-9
                feat=features(rgb,z,K,orb,a);match=None;added=0
                if len(feat[0])>=a.min_inliers:
                    if not poses:match=(-1,np.eye(4),0)
                    else:
                        for j in range(len(poses)-1,max(-1,len(poses)-4),-1):
                            m=estimate(feats[j],feat,K,a.min_inliers)
                            if m is not None:
                                T,count=m;dt=max(.001,t-times[j])
                                if np.linalg.norm(T[:3,3])<=max(.15,2*dt) and Rotation.from_matrix(T[:3,:3]).magnitude()<=max(.2,3*dt):match=(j,T,count);break
                        # Recovery searches bounded historical anchors, not just stale recent frames.
                        if match is None and anchors:
                            candidates=anchors[-a.recovery_candidates:]
                            for j in reversed(candidates):
                                m=estimate(feats[j],feat,K,max(25,a.min_inliers),True)
                                if m is not None:match=(j,*m);break
                if match is None:
                    failures+=1;wr.writerow([frame,t,0,len(feat[0]),0,0])
                else:
                    j,T,count=match;k=len(poses);poses.append(np.eye(4) if j<0 else poses[j]@T);feats.append(feat);times.append(t)
                    if j>=0:edges.append((j,k,T,min(2.,max(.5,np.sqrt(count/40)))))
                    if k%a.map_every==0:clouds[k]=sample_cloud(rgb,z,K,a)
                    if k%a.loop_every==0:
                        eligible=[i for i in anchors if k-i>=a.loop_gap]
                        # Cheap spatial shortlist plus evenly spaced history for large drift.
                        near=sorted(eligible,key=lambda i:np.linalg.norm(poses[i][:3,3]-poses[k][:3,3]))[:4]
                        distant=eligible[::max(1,len(eligible)//4)][:4]; candidates=list(dict.fromkeys(near+distant))
                        for i in candidates:
                            m=estimate(feats[i],feat,K,max(30,a.min_inliers),True)
                            if m is None:continue
                            # Require a second independent nearby reference to agree.
                            i2=i+1
                            if i2>=k:continue
                            m2=estimate(feats[i2],feat,K,max(25,a.min_inliers),True)
                            if m2 is None:continue
                            err=np.linalg.inv(poses[i]@m[0])@poses[i2]@m2[0]
                            if np.linalg.norm(err[:3,3])<.18 and Rotation.from_matrix(err[:3,:3]).magnitude()<.12:
                                edges.extend([(i,k,m[0],2.),(i2,k,m2[0],1.5)]);loops+=1;added=1;break
                        anchors.append(k)
                    wr.writerow([frame,t,1,len(feat[0]),count,added])
                if processed%25==0:print(f'{processed} frames | {len(poses)} tracked | {loops} loops | {processed/max(.001,time.monotonic()-start):.1f} fps',flush=True)
                if n>=cam.get_svo_number_of_frames():break
    finally:cam.close()
    if len(poses)<2:raise RuntimeError('Too few poses; widen --center-width or use --stride 1')
    poses=np.array(poses);final=graph_opt(poses,edges) if loops else poses.copy()
    for name,Ts in [('initial_trajectory.txt',poses),('CameraTrajectory.txt',final)]:
        np.savetxt(out/name,np.column_stack((times,Ts[:,:3,3],Rotation.from_matrix(Ts[:,:3,:3]).as_quat())),fmt='%.9f')
    fuse(out,final,clouds,a);print(f'Tracked {len(poses)}/{processed}; {failures} failures, {loops} loops; {time.monotonic()-start:.1f}s')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('svo',type=Path);p.add_argument('--output',type=Path)
    for name,typ,default in [('width',int,640),('stride',int,1),('features',int,1600),('min-inliers',int,15),('center-width',float,.30),('bottom-mask',float,.10),('min-range',float,.3048),('max-range',float,5.),('point-stride',int,6),('map-every',int,3),('voxel',float,.04),('loop-every',int,25),('loop-gap',int,60),('recovery-candidates',int,12)]:p.add_argument('--'+name,type=typ,default=default)
    p.add_argument('--depth-mode',default='PERFORMANCE');a=p.parse_args();a.svo=a.svo.expanduser().resolve()
    if not a.svo.is_file():p.error('SVO not found')
    if not (0<a.center_width<=1 and 0<=a.bottom_mask<1 and 0<=a.min_range<a.max_range and a.voxel>0 and min(a.stride,a.point_stride,a.map_every,a.loop_every,a.loop_gap,a.recovery_candidates)>=1 and a.width>=160 and a.features>=100 and a.min_inliers>=6):p.error('Invalid settings')
    out=(a.output or a.svo.parent/'orb_cuda_reconstruction').resolve();out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2);run(a,out)
if __name__=='__main__':main()
