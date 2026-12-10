import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import csv, math
from numba import njit
from pathlib import Path
P=Path(__file__).parent
# Y is vertical; front is +Z. All geometry is polygonal.
colors={'black':(37,48,62),'white':(239,244,246),'orange':(245,170,65),'eye':(12,18,24),'snow':(222,239,247),'ice':(125,190,218),'rock':(174,209,228)}
def load_obj(name):
    v=[];f=[];m='snow'
    for line in (P/name).read_text().splitlines():
        a=line.split()
        if not a:continue
        if a[0]=='v':v.append(list(map(float,a[1:4])))
        if a[0]=='usemtl':m=a[1]
        if a[0]=='f':f.append((*[int(x.split('/')[0])-1 for x in a[1:4]],m))
    return np.array(v),f
def rotation(x,y,z):
    x,y,z=np.radians([x,y,z]);a,b=np.cos(x),np.sin(x);c,d=np.cos(y),np.sin(y);e,f=np.cos(z),np.sin(z)
    Rx=np.array([[1,0,0,0],[0,a,-b,0],[0,b,a,0],[0,0,0,1]])
    Ry=np.array([[c,0,d,0],[0,1,0,0],[-d,0,c,0],[0,0,0,1]])
    Rz=np.array([[e,-f,0,0],[f,e,0,0],[0,0,1,0],[0,0,0,1]])
    return Rz@Ry@Rx
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
@njit(cache=True)
def raster(img,pts,depth,ids,rgb):
    h,w=img.shape[:2]; zbuf=np.full((h,w),1e20)
    for k in range(len(ids)):
        a,b,c=ids[k]; za,zb,zc=depth[a],depth[b],depth[c]
        if min(za,zb,zc)<=.15:continue
        ax,ay=pts[a];bx,by=pts[b];cx,cy=pts[c]
        den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if abs(den)<1e-8:continue
        for y in range(max(0,int(min(ay,by,cy))),min(h,int(max(ay,by,cy))+1)):
            for x in range(max(0,int(min(ax,bx,cx))),min(w,int(max(ax,bx,cx))+1)):
                u=((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))/den
                v=((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))/den; q=1-u-v
                if min(u,v,q)<0:continue
                iz=u/za+v/zb+q/zc; z=1/iz
                if z>=zbuf[y,x]:continue
                zbuf[y,x]=z
                for j in range(3):img[y,x,j]=min(255,max(0,(u*rgb[k,0,j]/za+v*rgb[k,1,j]/zb+q*rgb[k,2,j]/zc)*z))
def render(start=0, stop=None):
    pv,pf=load_obj('penguin.obj');lv,lf=load_obj('landscape.obj'); frames=[]; W,H=1100,620
    for idx,row in enumerate(np.loadtxt(P/'timeline.csv',delimiter=',',skiprows=1,ndmin=2)[start:stop],start):
        t,x,y,z,rx,ry,rz,lx,ly,lz,cx,cy,cz,crx,cry,crz,body_rx,body_ry,body_rz=row; light=np.array([lx,ly,lz]);cam=np.array([cx,cy,cz]);R=rotation(crx,cry,crz)[:3,:3]
        # camera local -Z is forward; inverse rotation transforms world to camera
        # Separate rigid transformations for feet, flippers and body.
        local=pv.copy(); phase=2*np.pi*t; block=28*19
        for j,side in [(10,-1),(11,1)]:
            sl=slice(j*block,(j+1)*block); a=phase+(0 if side==-1 else np.pi)
            local[sl,2]+=.19*np.sin(a); local[sl,1]+=.15*max(0,np.cos(a))
        for j,side in [(8,-1),(9,1)]:
            sl=slice(j*block,(j+1)*block); pivot=np.array([side*.53,1.52,0]); local[sl]=(local[sl]-pivot)@rotation(9*np.sin(phase)*side,0,0)[:3,:3].T+pivot
        pivot=np.array([0,.30,0]); local[:10*block]=(local[:10*block]-pivot)@rotation(body_rx,body_ry,body_rz)[:3,:3].T+pivot
        M=rotation(rx,ry,rz);v=(np.c_[local,np.ones(len(local))]@M.T)[:,:3]; center=(v.min(axis=0)+v.max(axis=0))/2; T=np.eye(4); T[:3,3]=np.array([x,y,z])-center; v=(np.c_[v,np.ones(len(v))]@T.T)[:,:3]
        def project(v):
            q=(v-cam)@R; depth=-q[:,2];return np.c_[W/2+1169* q[:,0]/np.maximum(depth,.1),H/2-1169* q[:,1]/np.maximum(depth,.1)],depth
        im=Image.new('RGB',(W,H));d=ImageDraw.Draw(im)
        for yy in range(H):
            f=min(1,yy/(H*.55));d.line((0,yy,W,yy),fill=tuple(int(a+(b-a)*f) for a,b in zip((110,157,205),(255,190,157))))
        # painter sorting of visible triangular faces
        def draw_mesh(v,f,smooth=False):
            ids=np.array([a[:3] for a in f]); tri=v[ids]; raw=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); n=unit(raw); centers=tri.mean(axis=1); pts,depth=project(v)
            if smooth:
                normals=np.zeros_like(v)
                for j in range(3):np.add.at(normals,ids[:,j],raw)
                # weld duplicated pole vertices within each ellipsoid
                for k in range(0,len(v),block):
                    for j in (k,k+18*28):normals[j:j+28]=normals[j:j+28].sum(axis=0)
                normals=unit(normals); L=unit(light-v); V=unit(cam-v); diffuse=np.maximum(0,(normals*L).sum(axis=1)); spec=np.maximum(0,(normals*unit(L+V)).sum(axis=1))**28
                shade=.48+.52*diffuse; base=np.array([colors[a[3]] for a in f]); rgb=np.clip(base[:,None,:]*shade[ids,None]+32*spec[ids,None],0,255)
            else:
                intensity=np.maximum(0,np.sum(n*unit(light-centers),axis=1)); base=np.array([colors[a[3]] for a in f]); rgb=np.repeat((base*(.62+.38*intensity[:,None]))[:,None,:],3,axis=1)
            arr=np.array(im); raster(arr,pts,depth,ids,rgb); im.paste(Image.fromarray(arr))
        # ground plane fills lower part, then distant ice geometry
        sx=int(W*.22-t*12);sy=int(H*.16)
        d.ellipse((sx-42,sy-42,sx+42,sy+42),fill=(255,237,196))
        d.rectangle((0,H/2,W,H),fill=colors['snow']);draw_mesh(lv,lf)
        # project actual model vertices from point light onto y=0, union of triangles
        shadow=light+(v-light)*(light[1]/np.maximum(light[1]-v[:,1],.01))[:,None]; sp,_=project(shadow); mask=Image.new('L',(W,H));md=ImageDraw.Draw(mask)
        for a,b,c,m in pf:md.polygon([tuple(sp[j]) for j in (a,b,c)],fill=105)
        im.paste((83,112,150),(0,0,W,H),mask.filter(ImageFilter.GaussianBlur(7)));d=ImageDraw.Draw(im);draw_mesh(v,pf,True)
        im=im.resize((1000,562),Image.Resampling.LANCZOS)
        im.save(P/'frames'/f'{idx:04d}.png',compress_level=1)
        if idx==0:im.save(P/'preview.png')
if __name__=='__main__':
    for line in (P/'materials.mtl').read_text().splitlines():
        parts=line.split()
        if not parts: continue
        if parts[0]=='newmtl': name=parts[1]
        if parts[0]=='Kd': colors[name]=tuple(round(float(v)*255) for v in parts[1:4])
    import sys, subprocess
    (P/'frames').mkdir(exist_ok=True)
    render(*map(int,sys.argv[1:]))
    if len(sys.argv)==1:
        subprocess.run(['ffmpeg','-y','-framerate','16','-i',str(P/'frames/%04d.png'),'-filter_complex','[0:v]split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0',str(P/'penguin.gif')],check=True)
