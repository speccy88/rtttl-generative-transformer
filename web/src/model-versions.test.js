import test from 'node:test';
import assert from 'node:assert/strict';
import { MODEL_VERSIONS,V1_RELEASE,requireModelVersion,requestedModelVersion,requireManifestPath,validateModelManifest,modelSessionKey } from './model-versions.js';
const site='https://example.test/rtttl/';
test('V1 remains the only qualified release and resolves exactly existing artifact pins',()=>{
 assert.equal(requireModelVersion().version,1);
 assert.deepEqual(MODEL_VERSIONS.map(v=>[v.version,v.qualified]),[[1,true],[2,false]]);
 assert.equal(requireManifestPath(undefined), 'model-manifest.json');
 const manifest=validateModelManifest({...V1_RELEASE},1,site);
 assert.equal(manifest.modelUrl,V1_RELEASE.modelUrl);
 assert.equal(manifest.tokenizerUrl,V1_RELEASE.tokenizerUrl);
 assert.equal(manifest.runtimeBaseUrl,site+'runtime/ort/');
 assert.equal(manifest.modelBytes,8784194);
 assert.equal(JSON.parse(modelSessionKey(manifest))[0],1);
 assert.notEqual(modelSessionKey(manifest),modelSessionKey(validateModelManifest({...V1_RELEASE},1,'https://another.test/')));
});
test('V2 release metadata cannot authorize a request, even with copied hashes or fabricated approval',()=>{
 for(const version of [2,3,'2',null]) assert.throws(()=>requireModelVersion(version),/qualified|Unknown/);
 assert.throws(()=>requireManifestPath('model-v2-manifest.json',2),/not qualified/);
 assert.throws(()=>validateModelManifest({...V1_RELEASE,version:2,qualified:true},2,site),/not qualified/);
 assert.throws(()=>validateModelManifest({...V1_RELEASE,version:2},1,site),/version mismatch/);
 assert.throws(()=>modelSessionKey({version:2,abi:'compound'}),/Unqualified/);
 assert.equal(requestedModelVersion({}),1);
 assert.throws(()=>requestedModelVersion({options:{modelVersion:2}}),/not qualified/);
 assert.throws(()=>requestedModelVersion({modelVersion:1,options:{modelVersion:2}}),/Conflicting/);
 assert.throws(()=>requestedModelVersion({modelVersion:null}),/Unknown/);
 assert.throws(()=>requestedModelVersion({modelVersion:undefined}),/Missing/);
});
test('unknown manifest paths, missing fields, changed artifact identity, and URL tricks fail closed',()=>{
 for(const path of ['https://untrusted.test/model.json','../model-manifest.json','model-manifest.json?other=1']) assert.throws(()=>requireManifestPath(path),/Unknown/);
 for(const mutated of [{...V1_RELEASE,modelUrl:'https://other.test/model.onnx'},
  {...V1_RELEASE,sourceWeightsSha256:'0'.repeat(64)}, {...V1_RELEASE,modelBytes:8784195},
  {...V1_RELEASE,contextLength:512},{...V1_RELEASE,tokenizerSha256:null},{...V1_RELEASE,inputName:'events'},
  {...V1_RELEASE,runtimeBaseUrl:'https://untrusted.test/'},{...V1_RELEASE,extra:true}]){
  assert.throws(()=>validateModelManifest(mutated,1,site),/does not match/);
 }
 const missing={...V1_RELEASE};delete missing.tokenizerSha256;
 assert.throws(()=>validateModelManifest(missing,1,site),/does not match/);
 assert.throws(()=>validateModelManifest(V1_RELEASE,1,'file:///tmp/'),/Invalid studio/);
});
