import torch, torch.nn as nn, torch.nn.functional as F
H=96; D=96; NF=35
def pace(sec): return (torch.log(sec.float().clamp(15,7200))-5.2)/1.5
def wc(cp): return 100/(1+torch.exp(-0.00368208*cp))
def unpack(m):
    """m: uint8 (...,16) -> cpB,cpA floats, rest long"""
    m=m.long(); s=lambda a,b:(lambda v:torch.where(v>32767,v-65536,v))(a+256*b).float()
    return s(m[...,0],m[...,1]),s(m[...,2],m[...,3]),m[...,4:]
def base18(cb,ca,r,pc):
    """the 18 inputs of the current model (moveInputs)"""
    b,a=wc(cb),wc(ca); loss=(b-a).clamp(min=0); cl=(cb-ca).clamp(min=0); f=r[...,5]; ply=r[...,4].float(); bal=r[...,3].float(); bal=torch.where(bal>127,bal-256,bal)
    return [b/50-1,1-(b-50).abs()/50,loss.clamp(max=30)/15,torch.log1p(cl/15)/2,torch.exp(-loss/1.5),(loss>=10).float(),cb/1000,ca/1000,torch.log(r[...,0].float().clamp(min=1))/2-1.5,r[...,1].float().clamp(max=8)/4-.5,r[...,2].float()/31-1,bal.clamp(-12,12)/8,ply.clamp(max=100)/50-1,torch.exp(-ply/10),(f&1).float(),((f>>1)&1).float(),((f>>2)&1).float(),pc.expand_as(b)]
def feats(cb,ca,r,pc):
    x=base18(cb,ca,r,pc); f=r[...,5]; f2=r[...,10]; b,a=wc(cb),wc(ca); loss=(b-a).clamp(min=0)
    x+=[((f>>i)&1).float() for i in (3,4,5,6,7)]+[(f2&1).float(),((f2>>1)&1).float(),((f2>>2)&1).float(),(f2>>4).float().clamp(max=3)/3,r[...,11].float()/5]
    cap=r[...,7]; x+=[torch.tensor([0,1,3,3,5,9,0,0],device=cap.device).float()[cap]/5]+[(loss>=t).float() for t in (3,20)]+[(loss<.5).float(),(ca-cb).clamp(0,300)/300,torch.sqrt(loss.clamp(max=50))/4,((loss<.5)&(r[...,0]>=20)).float()]
    return torch.stack(x[:NF],-1)
def game_in(n,pc): n=n.float(); return torch.stack([torch.log(n)-3.3,3/torch.sqrt(n)-.6,pc,pc*pc-.5],-1)
class Net(nn.Module):
    """per-move net -> pooled by mean, spread (std), 4 attention heads -> rating"""
    def __init__(s):
        super().__init__(); s.emb=nn.Embedding(384,12); s.a=nn.Linear(NF+12,H); s.b=nn.Linear(H,D); s.att=nn.Linear(D,4); s.c=nn.Linear(6*D+4,96); s.d=nn.Linear(96,48); s.o=nn.Linear(48,2); s.drop=nn.Dropout(.1); nn.init.normal_(s.emb.weight,std=.3)
    def forward(s,cb,ca,r,mask,n,sec):
        pc=pace(sec); x=feats(cb,ca,r,pc[:,None]); e=s.emb((r[...,6]-1).clamp(0,5)*64+r[...,9].clamp(0,63))
        L=lambda z:F.leaky_relu(z,.02)
        v=L(s.b(L(s.a(torch.cat([x,e],-1))))); m=mask[...,None].to(v.dtype); nn_=n[:,None].to(v.dtype)
        mean=(v*m).sum(1)/nn_; std=torch.sqrt((((v-mean[:,None])**2)*m).sum(1)/nn_+1e-4)
        w=torch.softmax(s.att(v).float().masked_fill(~mask[...,None],-1e9),1).to(v.dtype); at=torch.einsum('bmh,bmd->bhd',w,v).flatten(1)
        o=s.o(L(s.d(s.drop(L(s.c(torch.cat([mean,std,at,game_in(n,pc).to(v.dtype)],1)))))))
        return o[:,0],o[:,1].clamp(-3,1.5)   # (rating-1500)/500, log error
