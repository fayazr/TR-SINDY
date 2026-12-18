from common import *
import re
F=json.load(open(D+'films.json'))
R=[('Drishti','Drish-tee'),('Gathi','Gadhi'),('Bhavan','Bhaavan'),('SINDy-PI','Sindy P I'),('SINDy','Sindy'),('PDE-FIND','P D E Find'),('TV-L1','T V L one'),('dlib','dee-lib'),('OpenCV','Open C V'),('Auto-MOT','Auto M O T'),('HDF5','H D F five'),('NetCDF','Net C D F'),('CSV','C S V'),('FFT','F F T'),('ConvLSTM','Conv L S T M'),('VAEs','V A Es'),('ADS-B','A D S B'),('Eotvos','Ert-versh'),('metre-per-pixel','meter-per-pixel'),('DeepONet','Deep O Net'),('EV ','E V '),('3D','three-D')]
say=tts()
def gaps(y,sr):
    iv=librosa.effects.split(y,top_db=40); return max([(b[0]-a[1])/sr for a,b in zip(iv[:-1],iv[1:])]+[0])
for k,(d,_) in F.items():
    for j,l in enumerate(json.load(open(d+'/vo/timeline.json'))['lines']):
        t=l['text']
        for a,b in R: t=t.replace(a,b)
        best=None
        for n in range(3):
            w,sr=say(t,7+n); y,_=librosa.effects.trim(w,top_db=40); g=gaps(y,sr); dur=len(y)/sr
            cps=len(t)/dur; ok=g<0.85 and 9<cps<19
            print(k,j,n,f'dur {dur:.2f} cps {cps:.1f} gap {g:.2f}',ok,flush=True)
            sc=(0 if ok else 10)+abs(cps-14)
            if best is None or sc<best[0]: best=(sc,y,sr)
            if ok and n>=1: break
        sf.write(f'lines/{k}_{j:02d}.wav',best[1],best[2])
print('DONE')
