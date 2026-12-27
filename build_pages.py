"""Generate static entry points for direct visits. Navigation within the site retains in-memory runs."""
from pathlib import Path
root=Path(__file__).parent/'dist'
html=(root/'index.html').read_text()
for key,title in [('neurons','Neuron explorer'),('trace','Output trace'),('compare','Study comparison'),('docs','Docs'),('guide','Docs'),('method','Method'),('samples','Test samples'),('import','Import data'),('export','Export run'),('focus','Focus view'),('examples','Precomputed examples'),('run','My run')]:
    path=root/key/'index.html'
    path.parent.mkdir(exist_ok=True)
    path.write_text(html.replace('LayerScope · Layers','LayerScope · '+title))
