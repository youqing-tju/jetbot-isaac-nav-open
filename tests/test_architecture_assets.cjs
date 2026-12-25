const test=require('node:test');
const assert=require('node:assert/strict');
const Core=require('../tools/architecture/editor_core.js');
const rows=[
  {moduleId:'M06',name:'Office observation encoding',path:'C:/repo/office_nav/envs/base.py',oldPath:'student3_stage3/office_ppo.py',status:'Needs adaptation'},
  {moduleId:'M09',name:'Legacy scene backup',path:'C:/repo/archive/factory/common.sh',oldPath:'factory/.bak/common.sh',status:'Archived'},
];
test('search finds both functional names and original delivery paths',()=>{
  assert.equal(Core.filterAssets(rows,{query:'OFFICE_PPO'}).length,1);
  assert.equal(Core.filterAssets(rows,{query:'observation'}).length,1);
  assert.equal(Core.filterAssets(rows,{query:'not present'}).length,0);
});
test('module and status filters compose without changing the inventory',()=>{
  assert.equal(Core.filterAssets(rows,{moduleId:'M09',status:'Archived'}).length,1);
  assert.equal(Core.filterAssets(rows,{moduleId:'M06',status:'Archived'}).length,0);
  assert.equal(rows.length,2);
});
test('save state retains independent asset rows and migration provenance',()=>{
  const state={version:1,assets:rows,migration:[{old:'office_ppo.py',new:'base.py'}],diagrams:[]};
  assert.deepEqual(JSON.parse(Core.serializeState(state)),state);
});
