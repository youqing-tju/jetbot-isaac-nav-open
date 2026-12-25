const test=require('node:test');
const assert=require('node:assert/strict');
const Core=require('../tools/architecture/editor_core.js');
test('six reading groups cover each of the 15 modules once',()=>{
  const groups=Core.presentationGroups();
  assert.equal(groups.length,6);
  const ids=groups.flatMap(g=>g.modules);
  assert.equal(ids.length,15);assert.equal(new Set(ids).size,15);
  assert.equal(Core.groupForModule('M06'),'motion');
});
test('shared files display once while retaining module and naming relationships',()=>{
  const rows=[{moduleId:'M03',name:'Capture',path:'C:/repo/runner.py',oldPath:'old/a.py',status:'Existing'},
    {moduleId:'M04',name:'Alignment',path:'C:/repo/runner.py',oldPath:'old/a.py',status:'Existing'}];
  const result=Core.combineAssets(rows);
  assert.equal(result.length,1);assert.deepEqual(result[0].moduleIds,['M03','M04']);
  assert.deepEqual(result[0].names,['Capture','Alignment']);assert.deepEqual(result[0].oldPaths,['old/a.py']);
  assert.equal(rows.length,2);
});
test('legacy editor cache retains edited graphs and maps module/asset tabs into one section',()=>{
  const initial={bundleId:'workspace-v04',diagrams:[{id:'system',source:'new overview'},{id:'runtime',source:'baseline'}],assets:[{name:'new asset'}]};
  const old={bundleId:'jetbot-architecture-20261112-v03',modifiedAt:123,active:'assets',assetFilters:{moduleId:'M06'},diagrams:[{id:'runtime',source:'my edited graph'}],assets:[]};
  const result=Core.adoptDraft(initial,old);
  assert.equal(result.diagrams[1].source,'my edited graph');assert.equal(result.diagrams[0].source,'new overview');
  assert.equal(result.section,'modules');assert.equal(result.group,'motion');assert.equal(result.assets.length,1);
});
test('current workspace saves its reading location and edited diagram without replacing new asset data',()=>{
  const initial={bundleId:'workspace-v04',diagrams:[{id:'system',source:'original'}],assets:[{name:'current'}]};
  const saved={bundleId:'workspace-v04',modifiedAt:45,section:'review',group:'mapping',diagrams:[{id:'system',source:'edited'}],assets:[]};
  const result=Core.adoptDraft(initial,saved);
  assert.equal(result.section,'review');assert.equal(result.diagrams[0].source,'edited');assert.equal(result.assets[0].name,'current');
});
