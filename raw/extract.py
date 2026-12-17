import sys, io
from lxml import html, etree

inp = sys.argv[1]
out = sys.argv[2]

with open(inp, 'rb') as f:
    raw = f.read()

doc = html.fromstring(raw)

# Remove non-content elements
for tag in doc.xpath('//script | //style | //nav | //header | //footer | //noscript | //aside | //figure | //math | //svg'):
    tag.getparent().remove(tag)

# Prefer main article content, fall back to body
nodes = doc.xpath('//main | //article')
if nodes:
    root = nodes[0]
else:
    root = doc.xpath('//body')
    root = root[0] if root else doc

text = root.text_content()
lines = [ln.strip() for ln in text.splitlines()]
lines = [ln for ln in lines if ln]
result = '\n'.join(lines)

with open(out, 'w', encoding='utf-8') as f:
    f.write(result)

print("chars:", len(result), "lines:", len(lines))