import json,sys
m=json.load(open(sys.argv[1],encoding='utf-8'))
print('| Method | Three-way EPE (m) | BNEPE |')
print('|---|---:|---:|')
for k in ('FastNSF','SeFlow_common_GT'):
 x=m[k]
 print(k,x['three_way']['Three-way'],x['bnepe']['Mean']['Dynamic'],sep=' | ')
