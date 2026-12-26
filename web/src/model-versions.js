// Code-owned release registry. A manifest supplied by a caller is data, not a
// release qualification or permission to fetch another model.
const V1_REVISION='6b703647b135f1e857bf6e77b1d751cd3c137b23';
const V1_BASE=`https://huggingface.co/charlie88agent/rtttl-generative-transformer/resolve/${V1_REVISION}/browser/`;
export const V1_RELEASE=Object.freeze({
  version:1, modelUrl:V1_BASE+'model.onnx',tokenizerUrl:V1_BASE+'tokenizer.json',
  modelBytes:8784194,modelSha256:'2903d830ed8226466fa54e1520c74a162f1745bf92b3e70c29a85e6beb79f6ba',
  tokenizerSha256:'0d294b28e14689544db7ab74f690e432f5dd02bb7dbcfc620b0f5937fe31252b',
  contextLength:256,vocabSize:940,runtimeBaseUrl:'runtime/ort/',inputName:'input_ids',outputName:'logits',
  sourceWeightsSha256:'80ca4903e453d84ced365107869b696722afc614b8a4b157023db01f451eb667',
});
export const MODEL_VERSIONS=Object.freeze([
  Object.freeze({version:1,label:'V1 · current small model',qualified:true,manifestPath:'model-manifest.json',abi:'flat-token-v1'}),
  Object.freeze({version:2,label:'V2 · research, unavailable',qualified:false,manifestPath:null,abi:null,
    reason:'No reviewed compound ONNX export, artifact hashes, browser parity, or release qualification.'}),
]);
export function requireModelVersion(version=1) {
  const entry=MODEL_VERSIONS.find(x=>x.version===version);
  if(!entry)throw new Error('Unknown melody model version.');
  if(!entry.qualified)throw new Error('V2 is not qualified for browser generation. Select V1; no V2 download was started.');
  return entry;
}
export function requestedModelVersion(message) {
  const outer=Object.hasOwn(message,'modelVersion'),inner=message.options&&Object.hasOwn(message.options,'modelVersion');
  if(outer&&inner&&message.modelVersion!==message.options.modelVersion)throw new Error('Conflicting requested model versions.');
  const version=outer?message.modelVersion:inner?message.options.modelVersion:1;
  if(version===undefined)throw new Error('Missing explicitly requested model version.');
  return requireModelVersion(version).version;
}
export function validateModelManifest(value,version=1,siteBase) {
  const release=requireModelVersion(version);
  if(!value||typeof value!=='object'||Array.isArray(value)||value.version!==release.version)throw new Error('Melody release version mismatch.');
  // Exact current legacy release descriptor; a changed release requires a
  // separately reviewed code-owned registry entry and never an implicit fallback.
  const keys=Object.keys(V1_RELEASE);
  if(Object.keys(value).length!==keys.length||keys.some(k=>!Object.hasOwn(value,k)||value[k]!==V1_RELEASE[k]))throw new Error('Melody manifest does not match the qualified V1 release.');
  const base=new URL(siteBase);
  if(!['https:','http:'].includes(base.protocol)||base.username||base.password)throw new Error('Invalid studio base URL.');
  return Object.freeze({...V1_RELEASE,runtimeBaseUrl:new URL(V1_RELEASE.runtimeBaseUrl,base).href,abi:release.abi});
}
export function modelSessionKey(manifest) {
  if(manifest?.version!==1||manifest.abi!=='flat-token-v1')throw new Error('Unqualified melody session.');
  return JSON.stringify([manifest.version,manifest.abi,manifest.modelUrl,manifest.tokenizerUrl,
    manifest.runtimeBaseUrl,manifest.modelSha256,manifest.tokenizerSha256,manifest.sourceWeightsSha256,
    manifest.modelBytes,manifest.contextLength,manifest.vocabSize,manifest.inputName,manifest.outputName]);
}
export function requireManifestPath(value,version=1) {
  const entry=requireModelVersion(version);
  if(value!==undefined&&value!==null&&value!==entry.manifestPath)throw new Error('Unknown melody manifest path.');
  return entry.manifestPath;
}
