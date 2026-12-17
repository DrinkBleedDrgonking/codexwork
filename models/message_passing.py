import torch

def aggregate(x, edges, kind='sum', trace=False):
    if kind not in ('sum','mean','max'): raise ValueError(kind)
    rows=[]; records=[]
    for target in range(len(x)):
        source=edges[0, edges[1]==target]
        messages=x[source]
        if len(source)==0: out=x.new_zeros(x.shape[1])
        elif kind=='sum': out=messages.sum(0)
        elif kind=='mean': out=messages.mean(0)
        else: out=messages.max(0).values
        rows.append(out)
        records.append(dict(node=target,senders=source.tolist(),messages=messages.tolist(),aggregate=out.tolist(),updated=out.tolist()))
    result=torch.stack(rows)
    return (result,records) if trace else result
