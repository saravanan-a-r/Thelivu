# Step 2 of 3 for ASQA: keeps a question only when every answer sentence is supported by one passage (see asqa_write.py).
import pickle,re,collections,random
d=pickle.load(open('/home/admin1/projects/EchoMeBetter/adapter/answering_adapter/dataset/work/asqa/pulled.pkl','rb'))
STOP=set("a an the of in on at to for from by with and or is are was were be been it its this that which who whom what when where why how as into than then there their they he she his her them i you we our your not no yes do does did has have had will would can could should may might also after before during about over under between through up down out more most other some such only own same so very just".split())
norm=lambda s:re.sub(r'\W+',' ',(s or '').lower()).strip()
cw=lambda s:[w for w in norm(s).split() if w not in STOP and len(w)>1]
NUMWORDS=set("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty hundred thousand million billion first second third fourth fifth sixth seventh eighth ninth tenth once twice".split())
def keys(text):
    """names and numbers: capitalised words not starting a sentence, and every token with a digit"""
    out=set()
    for sent in re.split(r'(?<=[.!?])\s+',text):
        toks=re.findall(r"[\w'’-]+",sent)
        for i,t in enumerate(toks):
            if any(ch.isdigit() for ch in t) or t.lower() in NUMWORDS or (i>0 and t[:1].isupper() and t.lower() not in STOP):
                out.add(norm(t))
    return {k for k in out if k}
by=collections.defaultdict(list)
for u in d['units']: by[u['title']].append(u)
res=[];why=collections.Counter()
for r in d['rows']:
    units=[u for w in r['wikipages'] for u in by.get(w['title'],[])]
    if not units: why['no page']+=1; continue
    toks=[set(norm(u['text']).split()) for u in units]; ntext=[' '+norm(u['text'])+' ' for u in units]
    qtext=set(norm(r['ambiguous_question']).split())|{w for qa in r['qa_pairs'] for w in norm(qa['question']).split()}
    best=None
    # neighbour pairs (same article, consecutive units) count as one support unit
    idx={(u['title'],u['k']):i for i,u in enumerate(units)}
    supports=[(i,) for i in range(len(units))]+[(i,idx[(u['title'],u['k']+1)]) for i,u in enumerate(units) if (u['title'],u['k']+1) in idx]
    stoks=[set().union(*(toks[j] for j in sup)) for sup in supports]
    stext=[' '.join(ntext[j] for j in sup) for sup in supports]
    for a in r['annotations']:
        la=a['long_answer']; chosen=[]; good=True
        for sent in [x for x in re.split(r'(?<=[.!?])\s+',la) if cw(x)]:
            K={k for k in keys(sent) if not all(p in qtext for p in k.split())}; W=cw(sent)
            scored=[(all(' '+k+' ' in stext[t] for k in K), sum(w in stoks[t] or w in qtext for w in W)/len(W), -len(supports[t]), t) for t in range(len(supports))]
            ok,cv,_,t=max(scored)
            if not ok or cv<0.7: good=False; break
            for j in supports[t]:
                if j not in chosen: chosen.append(j)
        blob=' '.join(ntext[i] for i in chosen)
        sa_ok=all(any(' '+norm(x)+' ' in blob for x in qa['short_answers'] if norm(x)) for qa in r['qa_pairs'])
        words=cw(la); cov=sum(w in set(blob.split())|qtext for w in words)/max(1,len(words))
        cand=(good and len(chosen)<=4, sa_ok, cov, la, chosen)
        if best is None or cand[:3]>best[:3]: best=cand
    full,sa_ok,cov,la,chosen=best
    if not full: why['a sentence not supported by one passage (or >4 passages)']+=1; continue
    if not sa_ok: why['a sub-answer not in the passages']+=1; continue
    if cov<0.8: why['content support < 80%']+=1; continue
    why['kept']+=1
    res.append({'split':r['split'],'sample_id':r['sample_id'],'question':r['ambiguous_question'],'answer':la,
                'gold_units':[units[i] for i in chosen],'short':[x for qa in r['qa_pairs'] for x in qa['short_answers']],
                'pages':[w['title'] for w in r['wikipages']],'cov':cov})
print(why, collections.Counter(x['split'] for x in res), collections.Counter(len(x['gold_units']) for x in res))
pickle.dump(res,open('/home/admin1/projects/EchoMeBetter/adapter/answering_adapter/dataset/work/asqa/strict.pkl','wb'))
random.seed(23)
for x in random.sample(res,6):
    print('\n=== Q:',x['question'],'| cov',round(x['cov'],2),'\nA:',x['answer'][:500])
    for u in x['gold_units']: print('  [P]',u['title'],'|',u['text'][:260])
