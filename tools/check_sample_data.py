"""Validate sample pairs, pixel labels, split separation and source hashes."""
import hashlib,json
from pathlib import Path
from PIL import Image

root=Path(__file__).resolve().parents[1]/'sample_data'
total=0
for dataset in ['DeepCrack','CrackMap','TUT','CRACK500']:
    folder=root/dataset;manifest=json.loads((folder/'sample_manifest.json').read_text(encoding='utf-8'))
    hashes=set();groups=set();counts={'train':0,'val':0,'test':0}
    for sample in manifest['samples']:
        image=folder/sample['image'];mask=folder/sample['mask']
        with Image.open(image) as im,Image.open(mask) as gt:
            assert im.size==gt.size,(image,'image-mask size mismatch')
            assert set(gt.convert('L').getdata())<={0,255},(mask,'nonbinary label')
        sha=hashlib.sha256(image.read_bytes()).hexdigest()
        assert sha==sample['sha256'] and sha not in hashes
        assert sample['group'] not in groups
        hashes.add(sha);groups.add(sample['group']);counts[sample['phase']]+=1
    assert counts=={'train':2,'val':1,'test':1}
    assert sum(1 for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png','.bmp'])==8
    total+=len(manifest['samples']);print(dataset,counts)
print('PASS:',total,'image-mask pairs; no duplicate sample bytes or filename groups across demo splits')
