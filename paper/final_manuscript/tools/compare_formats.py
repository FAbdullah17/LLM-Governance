"""Compare current PDF/Word text where layout does not change reading order."""
from pathlib import Path
from docx import Document
import subprocess,re,unicodedata,json,hashlib
R=Path(__file__).resolve().parents[1]
d=Document(R/'manuscript.docx');t=subprocess.check_output(['pdftotext',str(R/'manuscript.pdf'),'-']).decode()
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
a=' '.join(p.text for p in d.paragraphs if p.style.style_id=='Abstract')
b=re.split(r'\b1\s+Introduction\b',t.split('\nAbstract\n',1)[1],maxsplit=1)[0]
start=re.search(r'(?:^|\n|\f)References\s*\n',t).end()
end=re.search(r'(?:\n|\f)A\s+Benchmark construction and policy',t[start:]).start()+start
pdfrefs=re.sub(r'(?m)^\s*\d+\s*$','',t[start:end])
wordrefs=' '.join(p.text for p in d.paragraphs if p.style.style_id=='Bibliography')
source=json.loads((R/'checks/word_source_manifest.json').read_text())
wordall=' '.join(x.text or '' for x in d.element.iter() if x.tag.endswith('}t'))
pdfall=re.sub(r'(?m)^\s*\d+\s*$','',t)
# Check each actual in-text citation group against both rendered text outputs.
citations=[]
for folder in ['sections','tables']:
 for p in (R/folder).glob('*.tex'):
  for kind,keys in re.findall(r'\\cite([pt])\{([^}]+)\}',p.read_text()):
   values=[source['citation_labels'][key.strip()] for key in keys.split(',')]
   if kind=='p':
    parts=[];previous=None
    for author,year in values:
     parts.append(year if author==previous else author+', '+year);previous=author
    rendered='('+'; '.join(parts)+')'
   else:rendered='; '.join(aa+' ('+y+')' for aa,y in values)
   rendered=rendered.replace(r'\&','&').replace('~',' ')
   citations.append({'citation':rendered,'in_pdf':norm(rendered) in norm(pdfall),'in_word':norm(rendered) in norm(wordall)})
checks={'abstract_matches':norm(a)==norm(b),'all_52_reference_entries_match':norm(wordrefs)==norm(pdfrefs),'in_text_citations_match':all(x['in_pdf'] and x['in_word'] for x in citations)}
report={'normalization':'NFKC, casefold, retain alphanumeric characters. Layout whitespace and punctuation excluded. Standalone PDF page numbers excluded. This is a normalized text check, not a pixel-equivalence claim.','checks':checks,'citation_groups':citations,'all_passed':all(checks.values()),'pdf_sha256':hashlib.sha256((R/'manuscript.pdf').read_bytes()).hexdigest(),'word_sha256':hashlib.sha256((R/'manuscript.docx').read_bytes()).hexdigest()}
(R/'checks/shared_text_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'all_passed':report['all_passed'],'checks':checks,'citation_groups':len(citations),'failed_citations':[x for x in citations if not (x['in_pdf'] and x['in_word'])]},indent=2))
raise SystemExit(0 if report['all_passed'] else 1)
