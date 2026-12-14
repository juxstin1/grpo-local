import re,html,sys
for n in sys.argv[1:]:
    t=open(n+'.html',encoding='utf-8',errors='ignore').read()
    t=re.sub(r'<(script|style)[^>]*>.*?</\1>','',t,flags=re.S)
    t=html.unescape(re.sub(r'<[^>]+>',' ',t)); t=re.sub(r'\s+',' ',t)
    open(n+'.txt','w',encoding='utf-8').write(t)
