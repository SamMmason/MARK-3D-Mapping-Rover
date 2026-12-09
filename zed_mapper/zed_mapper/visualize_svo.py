#!/usr/bin/env python3
"""Headless SVO/SVO2 to MP4 export. Run on a machine with ZED SDK + pyzed."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pyzed.sl as sl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('svo', type=Path, help='SVO or SVO2 file')
    p.add_argument('--output', type=Path, help='Output MP4 (default: visualization.mp4 beside SVO)')
    p.add_argument('--mode', choices=['left', 'stereo', 'depth', 'all'], default='all')
    p.add_argument('--width', type=int, default=640, help='Width of each panel')
    p.add_argument('--stride', type=int, default=1, help='Export every Nth frame')
    p.add_argument('--max-depth', type=float, default=5.0)
    a = p.parse_args()
    if not a.svo.is_file(): p.error(f'File not found: {a.svo}')
    if a.width < 2 or a.stride < 1 or a.max_depth <= 0: p.error('Invalid width, stride or depth')
    output = a.output or a.svo.with_name('visualization.mp4')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.resolve() == a.svo.resolve(): p.error('Output must differ from input')
    cam = sl.Camera()
    init = sl.InitParameters()
    init.set_from_svo_file(str(a.svo.resolve()))
    init.svo_real_time_mode = False
    init.coordinate_units = sl.UNIT.METER
    init.depth_mode = sl.DEPTH_MODE.PERFORMANCE if a.mode in ('depth','all') else sl.DEPTH_MODE.NONE
    status = cam.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f'Cannot open SVO: {status}')
    writer = None
    n = saved = 0
    try:
        info = cam.get_camera_information().camera_configuration
        fps = float(info.fps) or 30.0
        w = a.width // 2 * 2
        h = max(2, round(w * info.resolution.height / info.resolution.width / 2) * 2)
        panels = {'left':1,'stereo':2,'depth':2,'all':3}[a.mode]
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps/a.stride, (w*panels,h))
        if not writer.isOpened(): raise RuntimeError('Could not initialize MP4 encoder')
        left, right, depth = sl.Mat(), sl.Mat(), sl.Mat()
        runtime = sl.RuntimeParameters()
        total = cam.get_svo_number_of_frames()
        print(f'Exporting {total} frames to {output}', flush=True)
        def image(mat, view, title):
            cam.retrieve_image(mat, view)
            im = cv2.cvtColor(mat.get_data(), cv2.COLOR_BGRA2BGR)
            return label(cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA),title)
        def label(im,title):
            cv2.rectangle(im,(0,0),(min(w-1,310),30),(0,0,0),-1)
            cv2.putText(im,title,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            return im
        while True:
            status = cam.grab(runtime)
            if status == sl.ERROR_CODE.END_OF_SVOFILE_REACHED: break
            if status != sl.ERROR_CODE.SUCCESS: raise RuntimeError(f'Grab failed at frame {n}: {status}')
            n += 1
            if (n-1) % a.stride: continue
            views = [image(left,sl.VIEW.LEFT,f'Left | {(n-1)/fps:.2f} s')]
            if a.mode in ('stereo','all'): views.append(image(right,sl.VIEW.RIGHT,'Right'))
            if a.mode in ('depth','all'):
                cam.retrieve_measure(depth,sl.MEASURE.DEPTH)
                d = depth.get_data().copy()
                valid = np.isfinite(d) & (d>0)
                norm = np.zeros(d.shape,np.uint8)
                norm[valid] = np.clip(255*(1-d[valid]/a.max_depth),0,255).astype(np.uint8)
                color = cv2.applyColorMap(norm,cv2.COLORMAP_TURBO)
                color[~valid] = 0
                views.append(label(cv2.resize(color,(w,h),interpolation=cv2.INTER_NEAREST),f'Depth | 0-{a.max_depth:g} m'))
            writer.write(np.hstack(views))
            saved += 1
            if saved % 100 == 0: print(f'{n}/{total} frames processed',flush=True)
    finally:
        if writer is not None: writer.release()
        cam.close()
    print(f'Saved {saved} video frames: {output}',flush=True)

if __name__ == '__main__':
    main()
