const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm')
const ctx=vm.createContext({assert,console})
for(const name of ['model','network','trace'])vm.runInContext(fs.readFileSync('dist/'+name+'.js','utf8'),ctx)
vm.runInContext(`
let worst=0,checks=0
function close(x,y){
  const err=Math.abs(x-y)
  worst=Math.max(worst,err);checks++
  assert(err<1e-9, 'Mismatch '+x+' vs '+y)
}
const graph=TraceGraph.connect()
assert.equal(graph.groups.flat().length,87328)
assert.equal(graph.layers.flat().length,1866)
const tests=[[0,'pgd',.125],[2,'random',.15],[26,'fgsm',.3],[105,'pgd',0],[41,'pgd',.015],[359,'pgd',.23]]
for(const [idx,attack,eps] of tests){
  const s=model.test[idx],v=perturb(s,eps,attack),a=forward(s.x),b=forward(v)
  if(idx===0)assert.deepEqual([a.label,b.label],[9,5])
  if(eps===0)assert.equal(a.label,b.label)
  graph.setPair(s.x,v,a,b)
  for(const layer of graph.layers.slice(1))for(const n of layer){
    for(const [pass,net] of [['a',a],['b',b]]){
      const before=n.incoming.reduce((sum,e)=>sum+e[pass],n.bias)
      close(before,n.l===3?n[pass]:net.pre[n.l-1][n.i])
      close(n[pass],n.l===6?before:Math.max(0,before))
    }
    if(n.pre!==null)close(n.pre,n.incoming.reduce((r,e)=>r+e.term,0))
    if(n.l===3)close(1,n.incoming.reduce((r,e)=>r+e.coef,0))
    close(n.delta,n.incoming.reduce((r,e)=>r+e.local,0))
  }
  for(let k=0;k<10;k++){
    const {target,path}=graph.trace(k)
    for(const layer of graph.layers)close(target.delta,layer.reduce((r,n)=>r+n.trace,0))
    for(const g of graph.groups.slice(1))close(target.delta,g.reduce((r,e)=>r+e.trace,0))
    if(eps===0)assert.equal(path.length,0)
    else{
      assert.equal(path.length,7)
      close(target.bestTerm,path.slice(1).reduce((x,n)=>x*n.best.coef,path[0].delta))
    }
  }
  console.log(idx,attack,eps,a.label,b.label)
}
console.log({checks,worst})
`,ctx)
