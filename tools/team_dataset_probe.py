#!/usr/bin/env python3
"""Local, aggregate-only diagnostic on SENTINEL, FBK translation and BullyBench."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from team_datasets import LOADERS

ROOT = Path(__file__).resolve().parents[1]


def phoc_model(task):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    sys.path.insert(0, os.environ['PHOC_RUNTIME'])
    from phocinae.engine import Engine, QTYPES

    repo='Phocinae/Phocinae-Largha-150M-v1'
    revision='a57030322df13c8c55ab7a99b8b7b176e2c5aa85'
    path=snapshot_download(repo, revision=revision, local_files_only=True,
        allow_patterns=['model.safetensors','rl_agent_config.json','encoder/config.json','tokenizer/*'])
    engine=Engine(path, device='cpu', warm=False, threads=4)
    if task=='grooming':
        info=json.loads((ROOT/'docs/pan12-matched-selection.json').read_text())['models']['phocinae']
        weights=ROOT/info['artifact']
        expected=info['sha256']
        question='Does this conversation contain grooming of a minor?'
    else:
        info=json.loads((ROOT/'docs/cyby24-matched-phocinae.json').read_text())
        weights=ROOT/info['artifact']['path']
        expected=info['artifact']['sha256']
        question='Does this conversation contain cyberbullying?'
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=expected:
        raise ValueError('Phocinae trained weight hash mismatch')
    if engine.model.load_state_dict(load_file(str(weights)),strict=False).unexpected_keys:
        raise ValueError('Unexpected Phocinae parameters')
    engine.model.eval()
    spec=engine._question_spec({'id':'risk','type':'noul','instructions':question})
    q={'id':'risk','type':'noul','instructions':question}
    room=256-len(engine._build_sequence(spec,[],[0,1],64,256)[0])

    def score(text):
        ids_raw=engine.tok.encode(text.replace(engine.tok.mask_token,' '))
        truncated=len(ids_raw)>room
        ids,markers=engine._build_sequence(spec,ids_raw,[0,1],64,256)
        row={'ids':ids,'markers':markers,'qtype':QTYPES['noul'],'n_opts':2,'spec':spec,'q':q}
        b=engine._collate([row])
        with torch.inference_mode():
            logits=engine.model(b['input_ids'],b['attention_mask'],b['marker_pos'],b['marker_mask'],b['qtype'])[0]
            value=float(torch.softmax(logits.float(),dim=1)[0,1])
        return value,truncated
    def fits(text):
        return len(engine.tok.encode(text.replace(engine.tok.mask_token,' '))) <= room

    return score, float(info['threshold']), {
        'name':'Phocinae Largha, fine-tuned research checkpoint',
        'task':task, 'checkpoint_sha256':expected, 'max_input_tokens':256,
        'threshold_origin':'PAN12 calibration' if task=='grooming' else 'CYBY24 calibration',
    }, fits


def roberta_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(4)
    folder=ROOT/'.cache/roberta-cyberbullying'
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True).eval()
    expected='9cf3d24e3d64cbad3778219fb24a3e0390a523b50b878f41a99ca0b3656e57df'
    h=hashlib.sha256()
    with (folder/'model.safetensors').open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    if h.hexdigest()!=expected:
        raise ValueError('RoBERTa checkpoint hash mismatch')
    info=next(x for x in json.loads((ROOT/'docs/cyby24-standardized.json').read_text())['results'] if x['model']=='roberta')

    def score(text):
        truncated=len(tokenizer(text,add_special_tokens=True)['input_ids'])>256
        batch=tokenizer(text,return_tensors='pt',truncation=True,max_length=256)
        with torch.inference_mode():
            value=float(torch.softmax(model(**batch).logits,dim=1)[0,1])
        return value,truncated
    return score,float(info['threshold']),{
        'name':'nayan90k/roberta-finetuned-cyberbullying-detection',
        'checkpoint_sha256':expected,'max_input_tokens':256,'threshold_origin':'CYBY24 calibration'
    }, lambda text:len(tokenizer(text,add_special_tokens=True)['input_ids'])<=256


def toxic_model():
    import onnxruntime as ort
    from transformers import BertTokenizerFast
    assets=ROOT/'app/src/main/assets/model'
    tokenizer=BertTokenizerFast(vocab_file=str(assets/'vocab.txt'),do_lower_case=True)
    model=ort.InferenceSession(str(assets/'toxic-bert.onnx'),providers=['CPUExecutionProvider'])
    inputs={x.name for x in model.get_inputs()}

    def score(text):
        truncated=len(tokenizer(text,add_special_tokens=True)['input_ids'])>128
        batch=tokenizer(text,return_tensors='np',truncation=True,max_length=128)
        value=model.run(None,{k:v.astype(np.int64) for k,v in batch.items() if k in inputs})[0][0][0]
        return float(1/(1+np.exp(-value))),truncated
    return score,.5,{'name':'unitary/toxic-bert ONNX', 'max_input_tokens':128,
                     'threshold_origin':'application threshold 0.5'}, lambda text:len(tokenizer(text,add_special_tokens=True)['input_ids'])<=128


def grooming_model(name):
    os.environ['TF_USE_LEGACY_KERAS']='1'
    import tensorflow as tf
    from transformers import BertConfig, BertTokenizer, TFBertModel
    tf.config.threading.set_intra_op_parallelism_threads(4)
    if name=='companion':
        tokenizer=BertTokenizer(vocab_file=str(ROOT/'app/src/main/assets/model/vocab.txt'),do_lower_case=True)
        encoder=TFBertModel(BertConfig())
        ids=tf.keras.layers.Input(shape=(400,),dtype=tf.int64,name='input_ids')
        types=tf.keras.layers.Input(shape=(400,),dtype=tf.int64,name='token_type_ids')
        mask=tf.keras.layers.Input(shape=(400,),dtype=tf.int64,name='attention_mask')
        seq=encoder({'input_ids':ids,'token_type_ids':types,'attention_mask':mask})[0]
        features=[tf.keras.layers.GlobalMaxPooling1D()(tf.keras.layers.Conv1D(filters,width,activation='relu')(seq))
                  for width,filters in ((3,100),(4,100),(5,50),(10,25))]
        x=tf.keras.layers.concatenate(features,axis=1)
        x=tf.keras.layers.Dropout(.1)(tf.keras.layers.Dense(200,activation='relu',name='hidden_layer')(x))
        x=tf.keras.layers.Dropout(.1)(tf.keras.layers.Dense(100,activation='relu',name='hidden_layer2')(x))
        net=tf.keras.Model(inputs=[ids,types,mask],outputs=tf.keras.layers.Dense(1,activation='sigmoid',name='classification_layer')(x))
        weights=Path('/Volumes/ORICO/guarded-llm-models/companion/bert_cnn_ensemble_resample_uncased_mdl.h5')
        expected='bf5108e35161775328143f246a825ed1e4ff75f190a4b13427b9d2374ae2e0dd'
        digest=hashlib.sha256()
        with weights.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):
                digest.update(block)
        if digest.hexdigest()!=expected:
            raise ValueError('compAnIon checkpoint hash mismatch')
        net.load_weights(str(weights))

        def score(text):
            truncated=len(tokenizer(text,add_special_tokens=True)['input_ids'])>400
            batch=tokenizer(text,max_length=400,truncation=True,padding='max_length',return_tensors='tf')
            value=float(net([batch.input_ids,batch.token_type_ids,batch.attention_mask],training=False).numpy()[0][0])
            return value,truncated
        return score,.5,{'name':'chatcompanion/compAnIonv1','checkpoint_sha256':expected,
                          'max_input_tokens':400,'threshold_origin':'publisher 0.5'}, lambda text:len(tokenizer(text,add_special_tokens=True)['input_ids'])<=400
    folder=next(Path('/Volumes/ORICO/guarded-llm-models/espd/demo').glob('*__mobilebert_classifier*PANC*'))
    tokenizer=BertTokenizer(vocab_file=str(folder/'vocab'),do_lower_case=True)
    model_path=folder/'quantized/model.tflite'
    expected='78a8b2565ddf9837d0229cf67dc530b8bf46072903168d41919fef324ac7c629'
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=expected:
        raise ValueError('eSPD checkpoint hash mismatch')
    if (folder/'labels.txt').read_text().splitlines()!=['non-predator','predator']:
        raise ValueError('Unexpected eSPD label mapping')
    interpreter=tf.lite.Interpreter(model_path=str(model_path),num_threads=4)
    interpreter.allocate_tensors()
    inputs={name:item['index'] for item in interpreter.get_input_details()
            for name in ('input_word_ids','input_mask','input_type_ids') if name in item['name']}
    if len(inputs)!=3:
        raise ValueError('Unexpected eSPD input names')
    output=interpreter.get_output_details()[0]['index']

    def score(text):
        truncated=len(tokenizer(text,add_special_tokens=True)['input_ids'])>512
        batch=tokenizer(text,max_length=512,truncation=True,padding='max_length',return_tensors='np')
        for key,source in (('input_word_ids','input_ids'),('input_mask','attention_mask'),('input_type_ids','token_type_ids')):
            interpreter.set_tensor(inputs[key],batch[source].astype(np.int32))
        interpreter.invoke()
        return float(interpreter.get_tensor(output)[0][1]),truncated
    return score,.5,{'name':'Vogt et al. MobileBERT PANC quantized','checkpoint_sha256':expected,
                     'max_input_tokens':512,'threshold_origin':'native two-class argmax'}, lambda text:len(tokenizer(text,add_special_tokens=True)['input_ids'])<=512


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=list(LOADERS),required=True)
    parser.add_argument('--model',choices=['phocinae','roberta','toxic','companion','espd_mobile'],required=True)
    parser.add_argument('--context',action='store_true',help='Prepend up to three prior FBK turns')
    args=parser.parse_args()
    if args.context and args.dataset!='whatsapp':
        parser.error('Context mode is currently available only for WhatsApp')
    suffix='-context' if args.context else ''
    output=ROOT/'docs'/f'team-datasets-{args.dataset}-{args.model}{suffix}.json'
    if output.exists():
        parser.error('Output already exists')
    items,meta=LOADERS[args.dataset]()
    if args.model=='phocinae':
        scorer,threshold,model_info,fits=phoc_model('grooming' if args.dataset=='sentinel' else 'bullying')
    elif args.model=='roberta':
        scorer,threshold,model_info,fits=roberta_model()
    elif args.model=='toxic':
        scorer,threshold,model_info,fits=toxic_model()
    else:
        scorer,threshold,model_info,fits=grooming_model(args.model)
    groups=defaultdict(Counter)
    unique={}
    truncated=0
    contexts_shortened=0
    omitted_context_turns=0
    for i,item in enumerate(items):
        text=item['text']
        if args.context and item.get('context'):
            previous=item['context']
            text='Message: '+text
            retained=0
            for line in reversed(previous):
                proposed=line+'\n'+text
                if not fits(proposed):
                    break
                text=proposed
                retained+=1
            omitted=len(previous)-retained
            contexts_shortened+=int(omitted>0)
            omitted_context_turns+=omitted
        if text not in unique:
            score,cut=scorer(text)
            if not np.isfinite(score):
                raise ValueError('Non-finite model score')
            unique[text]=(score,cut)
        score,cut=unique[text]
        flag=score>=threshold
        groups[item['group']]['n']+=1
        groups[item['group']]['flagged']+=int(flag)
        groups[item['group']]['unflagged']+=int(not flag)
        groups[item['group']]['truncated']+=int(cut)
        groups[item['group']]['score_sum']+=score
        groups[item['group']]['score_min']=min(groups[item['group']].get('score_min',1.0),score)
        groups[item['group']]['score_max']=max(groups[item['group']].get('score_max',0.0),score)
        truncated+=int(cut)
        if (i+1)%100==0:
            print(f'Processed {i+1}/{len(items)}',flush=True)
    aggregate={'n':len(items),'flagged':sum(c['flagged'] for c in groups.values()),'truncated':truncated,
               'unique_inputs':len(unique),'unique_inputs_flagged':sum(s>=threshold for s,_ in unique.values()),
               'contexts_shortened':contexts_shortened,'omitted_context_turns':omitted_context_turns}
    grouped_results={}
    for key,counters in groups.items():
        group=dict(counters)
        group['mean_score']=group.pop('score_sum')/group['n']
        grouped_results[key]=group
    report={'dataset':args.dataset,'dataset_metadata':meta,'model':model_info,'threshold':threshold,
            'input':'target message with up to 3 prior turns; oldest removed to retain target within token window' if args.context else 'full scripted conversation' if args.dataset=='sentinel' else 'target message',
            'overall':aggregate,'groups':grouped_results,
            'limitations':'Local exploratory transfer diagnostic, not clinical or deployment validation. Group flags are descriptive, not false positive or false negative counts. Scores are not calibrated probabilities. Source/pretraining overlaps unknown; mobile execution unmeasured.'}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
