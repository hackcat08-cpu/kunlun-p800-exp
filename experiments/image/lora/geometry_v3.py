"""Source-to-output registration; reports unknown rather than inventing geometry."""
import cv2
import numpy as np


def register(reference,output,roi):
    ref=np.asarray(reference.convert('RGB'));out=np.asarray(output.convert('RGB'))
    detector=cv2.SIFT_create(nfeatures=1600,contrastThreshold=.015)
    k0,d0=detector.detectAndCompute(cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY),None)
    k1,d1=detector.detectAndCompute(cv2.cvtColor(out,cv2.COLOR_RGB2GRAY),None)
    result=dict(registered=False,inliers=0,roi_iou=None,scale=None,angle_degrees=None,execution_supported=False)
    if d0 is None or d1 is None or len(k1)<2:return result
    matches=cv2.BFMatcher().knnMatch(d0,d1,k=2)
    good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<.70*n.distance]
    if len(good)<8:return result
    p=np.float32([k0[m.queryIdx].pt for m in good]);q=np.float32([k1[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(7317)
    matrix,mask=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=3000,confidence=.995)
    if matrix is None or mask is None:return result
    count=int(mask.sum());result['inliers']=count
    if count<8 or count/len(good)<.35:return result
    scale=float(np.hypot(matrix[0,0],matrix[1,0]));angle=float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0])))
    if not .1<scale<12:return result
    inverse=cv2.invertAffineTransform(matrix)
    corners=np.array([[0,0,1],[512,0,1],[512,512,1],[0,512,1]],dtype=np.float64)@inverse.T
    box=[float(corners[:,0].min()),float(corners[:,1].min()),float(corners[:,0].max()),float(corners[:,1].max())]
    x0,y0,x1,y1=roi
    intersection=max(0,min(x1,box[2])-max(x0,box[0]))*max(0,min(y1,box[3])-max(y0,box[1]))
    union=(x1-x0)*(y1-y0)+(box[2]-box[0])*(box[3]-box[1])-intersection
    iou=intersection/union if union>0 else 0.
    result.update(registered=True,roi_iou=iou,scale=scale,angle_degrees=angle,
        recovered_source_box=box,execution_supported=bool(iou>=.45 and scale>=1.5 and abs(angle)<=8))
    return result
