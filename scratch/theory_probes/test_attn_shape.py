import sys, torch
sys.path.insert(0, '/home/ovais/QFormer_IQA_TTA/scratch')
_orig = sys.argv; sys.argv = [sys.argv[0]]
from run_full_test_5seed_prompt_coherent_tta import LightweightL10OnlyMeanPoolQFormer
sys.argv = _orig

m = LightweightL10OnlyMeanPoolQFormer(device='cpu')
pr = 'a photo of a person with distorted face and hands'
tok = m.model.tokenizer([pr], return_tensors='pt', padding=True)
q_atts = torch.ones((1, 32), dtype=torch.long)
mm_mask = torch.cat([q_atts, tok.attention_mask], dim=1)
out = m.model.Qformer.bert(
    tok.input_ids,
    query_embeds=m.model.query_tokens,
    attention_mask=mm_mask,
    encoder_hidden_states=torch.randn(1, 257, 1408),
    encoder_attention_mask=torch.ones((1, 257), dtype=torch.long),
    output_attentions=True,
    return_dict=True
)

for l_idx in [0, 2, 4, 6, 8, 10]:
    elem = out.cross_attentions[l_idx]
    if hasattr(elem, 'shape'):
        print('Layer index', l_idx, 'Layer', l_idx+1, 'shape:', elem.shape)
    elif isinstance(elem, tuple):
        print('Layer index', l_idx, 'Layer', l_idx+1, 'tuple len:', len(elem))
        for i, x in enumerate(elem):
            sh = getattr(x, 'shape', None)
            print('   item', i, type(x), sh)
