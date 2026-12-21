"""Evaluate retained F adapters on the unmodified course validation split."""
from config import MODEL, RECHECK_F_RUN, ROOT, TRAIN_DIR
from stage2_train import read_examples, save_json
from stage1_eval import parse_calls, score, render_chatml
import json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer
from peft import PeftModel
from collections import Counter
from datetime import datetime
path=TRAIN_DIR/'validation.jsonl'
run=RECHECK_F_RUN
out=run/datetime.now().strftime('course-validation-%Y%m%d-%H%M%S')
out.mkdir()
tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
data,_=read_examples(path,tok,4096,None)
rows=[json.loads(line)['messages'] for line in path.open()]
assert len(data)==len(rows)==200
args=TrainingArguments(output_dir=str(out),per_device_eval_batch_size=4,bf16=True,prediction_loss_only=True,report_to='none',disable_tqdm=True)
summary=dict(validation_file=str(path),total=len(rows),empty_targets=sum(json.loads(m[-1]['content'])==[] for m in rows),metrics={})
for step in (4875,3250):
    ck=run/f'checkpoint-{step}'
    model=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True),ck,is_trainable=True)
    model.config.use_cache=False
    trainer=Trainer(model=model,args=args,eval_dataset=data,processing_class=tok,data_collator=DataCollatorForSeq2Seq(tok,label_pad_token_id=-100))
    loss=trainer.evaluate()['eval_loss']
    print(step,loss,flush=True)
    model.eval()
    counts=Counter()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),(out/f'{step}.jsonl').open('w') as f:
        ordered=sorted(enumerate(rows,1),key=lambda p:len(data[p[0]-1]['input_ids']))
        for start in range(0,len(rows),32):
            batch=ordered[start:start+32]
            x=tok([render_chatml(m[0]['content'],m[1]['content']) for _,m in batch],padding=True,padding_side='left',add_special_tokens=False,return_tensors='pt').to('cuda')
            y=model.generate(**x,do_sample=False,max_new_tokens=256,use_cache=True,eos_token_id=[151643,151645],pad_token_id=151643)
            for (line,m),ids in zip(batch,y[:,x.input_ids.shape[1]:].tolist()):
                end=next((j for j,t in enumerate(ids) if t in (151643,151645)),len(ids))
                raw=tok.decode(ids[:end],clean_up_tokenization_spaces=False)
                target=json.loads(m[2]['content'])
                refs=[(c['name'],{k:[v] for k,v in c['arguments'].items()},set(c['arguments'])) for c in target]
                outcome=score(parse_calls(raw),refs)
                counts[outcome]+=1
                print(json.dumps(dict(line=line,raw=raw,reference=target,outcome=outcome),ensure_ascii=False),file=f)
    assert sum(counts.values())==200
    summary['metrics'][str(step)]=dict(eval_loss=loss,correct=counts['correct'],accuracy=counts['correct']/200,outcomes=counts)
    save_json(out/'summary.json',summary)
    del trainer,model
best=min(summary['metrics'],key=lambda s:summary['metrics'][s]['eval_loss'])
summary['lowest_loss_retained_step']=best
save_json(out/'summary.json',summary)
print(out,summary,flush=True)
for s in summary['metrics']:
    assert sorted(json.loads(l)['line'] for l in (out/f'{s}.jsonl').open())==list(range(1,201))
try:
    out_ref = out.relative_to(ROOT)
except ValueError:
    out_ref = out
doc=ROOT/'实验交接.md'
with doc.open('a') as f:
    print('\n## 7. F 组补测课程原始验证集\n',file=f)
    print(f"使用原始 200 条 validation.jsonl，含 {summary['empty_targets']} 条空调用标签。只复测留存权重，未重训。生成按原始标签严格匹配，不能与 500 题诊断集的准确率直接比较。\n",file=f)
    for s,m in sorted(summary['metrics'].items()):
        print(f"- 第 {int(s)//1625} 轮（{s} 步）验证损失 {m['eval_loss']:.6f}，生成正确 {m['correct']}/200（{m['accuracy']:.1%}）。",file=f)
    print(f"\n留存权重中第 {best} 步验证损失最低。第 1 轮权重已清理，原 F 组仍按自建集选点记录。[补测结果]({out_ref}/summary.json) · [复测代码](src/recheck_f.py)",file=f)
