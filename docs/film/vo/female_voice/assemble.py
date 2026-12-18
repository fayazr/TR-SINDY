import json,sys,numpy as np,soundfile as sf,librosa
D='/mnt/StorageDrive/fieldforge_tmp/tutorial_vo_female/'
F=json.load(open(D+'films.json'))
for k in sys.argv[1:]:
    src=json.load(open(F[k][0]+'/vo/timeline.json')); SR=48000
    t=0.6; out=np.zeros(int(SR*200),np.float32); lines=[]; scenes=[]; prev=None
    for j,l in enumerate(src['lines']):
        if prev is not None: t+= 0.55 if l['scene']!=prev else 0.24
        if l['scene']!=prev: scenes.append({'id':l['scene'],'start':round(t,3)})
        y,sr=sf.read(D+f'lines/{k}_{j:02d}.wav'); y=librosa.resample(y.astype(np.float32),orig_sr=sr,target_sr=SR)
        f=int(.008*SR); y[:f]*=np.linspace(0,1,f); y[-f:]*=np.linspace(1,0,f)
        a=int(t*SR); out[a:a+len(y)]+=y; e=t+len(y)/SR
        lines.append({'i':j,'scene':l['scene'],'start':round(t,3),'end':round(e,3),'text':l['text']}); t=e; prev=l['scene']
    total=round(t+0.42,3)
    for i,s in enumerate(scenes): s['end']=scenes[i+1]['start'] if i+1<len(scenes) else total
    out=out[:int(total*SR)]; out*=0.89/np.abs(out).max()
    sf.write(D+f'films/{k}/vo/vo.wav',out,SR,subtype='PCM_16')
    json.dump({'total':total,'scenes':scenes,'lines':lines},open(D+f'films/{k}/vo/timeline.json','w'),indent=1)
    print(k,'old',src['total'],'new',total)
