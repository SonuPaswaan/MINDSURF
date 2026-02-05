// Simple MongoDB SRV + Mongoose connectivity tester
const dns = require('dns').promises;
const mongoose = require('mongoose');
require('dotenv').config();

const MONGO_URI = process.env.MONGO_URI;

function hostFromSrvUri(uri){
  try{
    // mongodb+srv://user:pass@host/<...>
    const afterAt = uri.split('@').pop();
    // remove optional /path or ?query
    return afterAt.split('/')[0];
  }catch(e){
    return null;
  }
}

(async ()=>{
  console.log('Using MONGO_URI:', MONGO_URI);
  const host = hostFromSrvUri(MONGO_URI);
  console.log('Derived host for SRV lookup:', host);

  if(host){
    try{
      console.log('\nResolving SRV records with Node DNS...');
      const srv = await dns.resolveSrv('_mongodb._tcp.' + host);
      console.log('SRV OK:', srv);
    }catch(err){
      console.error('SRV resolve error:', err);
    }
  }else{
    console.warn('Could not derive host from MONGO_URI; skipping SRV resolve.');
  }

  console.log('\nAttempting mongoose.connect (serverSelectionTimeoutMS=5000)...');
  try{
    await mongoose.connect(MONGO_URI, { serverSelectionTimeoutMS: 5000 });
    console.log('✅ Mongoose connected successfully');
    await mongoose.disconnect();
  }catch(err){
    console.error('❌ Mongoose connection error:', err);
    if(err && err.reason) console.error('Reason:', err.reason);
  }
})();
