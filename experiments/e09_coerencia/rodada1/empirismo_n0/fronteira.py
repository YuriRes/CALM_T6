# N0: posicao de tokens repetidos adjacentes (ex. "the the") em relacao ao bloco K=4, retokenizando o texto
import json,sys,collections
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(sys.argv[1])
for f in sys.argv[2:]:
    d=json.load(open(f))
    por=collections.defaultdict(lambda: collections.Counter())
    loopini=collections.defaultdict(list)
    exato=collections.defaultdict(lambda:[0,0])
    for g in d["geracoes"]:
        ids=tok(g["texto"],add_special_tokens=False)["input_ids"]
        r=g["regra"]
        n=0
        for i in range(1,len(ids)):
            if ids[i]==ids[i-1] and tok.decode([ids[i]]).strip().isalpha():
                por[r][i%4]+=1  # i%4==0 -> segundo token eh 1o do bloco (dup atravessa fronteira)
        exato[r][0]+= (len(ids)==64); exato[r][1]+=1
        # inicio do primeiro 4-grama repetido
        seen={}
        for i in range(len(ids)-3):
            t=tuple(ids[i:i+4])
            if t in seen: loopini[r].append(seen[t]); break
            seen[t]=i
    print("==",f.split("/")[-1])
    for r in por if por else exato:
        c=por[r]; tot=sum(c.values())
        li=loopini[r]
        print(f"{r:16s} dups={tot:3d} pos(i%4: 0=atravessa fronteira)={[c[k] for k in range(4)]} len64={exato[r]} loops={len(li)} ini_mediano={sorted(li)[len(li)//2] if li else None} ini%4={collections.Counter(x%4 for x in li)}")
