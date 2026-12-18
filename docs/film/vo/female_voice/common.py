import torch,os,json,librosa,soundfile as sf,numpy as np
D='/mnt/StorageDrive/fieldforge_tmp/tutorial_vo_female/'
def tts():
    from qwen_tts import Qwen3TTSModel
    P='/mnt/StorageDrive/AnalysisPrograms/qwen3-tts/hf/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots/'; P+=os.listdir(P)[0]
    m=Qwen3TTSModel.from_pretrained(P,device_map='cuda:0',dtype=torch.bfloat16)
    pr=m.create_voice_clone_prompt(ref_audio=D+'ref_a0.wav',ref_text=open(D+'ref.txt').read(),x_vector_only_mode=False)
    def say(t,seed):
        torch.manual_seed(seed); w,sr=m.generate_voice_clone(text=t,language='English',voice_clone_prompt=pr); return w[0],sr
    return say
def phon():
    from transformers import Wav2Vec2ForCTC
    V={i:t for t,i in json.load(open(D+'w2v/vocab.json')).items()}
    a=Wav2Vec2ForCTC.from_pretrained(D+'w2v').eval()
    def ph(f):
        y,_=librosa.load(f,sr=16000); y=(y-y.mean())/(y.std()+1e-7)
        with torch.no_grad(): ids=a(torch.tensor(y)[None].float()).logits[0].argmax(-1).tolist()
        o=[];p=None
        for i in ids:
            if i!=p and not V[i].startswith('<'): o.append(V[i])
            p=i
        return ' '.join(o)
    return ph
