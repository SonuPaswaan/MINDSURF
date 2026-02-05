// server.js
require('dotenv').config();
const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');


const path = require('path');
const app = express();
app.use(cors());
app.use(express.json());

// Serve static files from backend directory
app.use(express.static(path.join(__dirname)));

// Route to serve second.html
app.get('/second', (req, res) => {
  res.sendFile(path.join(__dirname, 'second.html'));
});

const MONGO_URI = process.env.MONGO_URI;
const PORT = process.env.PORT || 5000;

if (!MONGO_URI) {
  console.error('❌ MONGO_URI not set. Put it in a .env file.');
  process.exit(1);
}
// Connect to MongoDB with retries to handle transient DNS/network errors
async function connectWithRetry(uri, attempts = 5, delayMs = 5000) {
  for (let i = 1; i <= attempts; i++) {
    try {
      await mongoose.connect(uri, { serverSelectionTimeoutMS: 5000 });
      console.log('✅ MongoDB connected');
      return true;
    } catch (err) {
      console.error(`❌ MongoDB connection attempt ${i} failed:`, err);
      if (i < attempts) {
        console.log(`Retrying in ${delayMs}ms...`);
        await new Promise((r) => setTimeout(r, delayMs));
        delayMs *= 2; // exponential backoff
      } else {
        console.error('❌ All MongoDB connection attempts failed. Continuing without DB; application will keep running and mongoose may retry in background.');
      }
    }
  }
  // Attach a listener so future connection errors are logged
  mongoose.connection.on('error', (e) => console.error('MongoDB connection error (event):', e));
  return false;
}

// Start connection attempts but don't exit the process on failure to avoid nodemon crash loops for transient errors
connectWithRetry(MONGO_URI).catch((e) => console.error('Unexpected error while connecting to MongoDB:', e));

const logSchema = new mongoose.Schema({
  userId: { type: String, required: true },
  url: String,
  title: String,
  timestamp: String,
  date: { type: String, default: () => new Date().toISOString().split('T')[0] }
});

const Log = mongoose.model('Log', logSchema);

// Save a log
app.post('/log_browsing', async (req, res) => {
  try {
    const { userId, url, title, timestamp } = req.body;
    if (!userId || !url || !title || !timestamp) {
      return res.status(400).json({ error: 'Missing required fields' });
    }
    const newLog = new Log({ userId, url, title, timestamp });
    await newLog.save();
    res.json({ success: true, log: newLog });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// Get logs (optionally filter by ?date=YYYY-MM-DD)
app.get('/get_logs/:userId', async (req, res) => {
  try {
    const query = { userId: req.params.userId };
    if (req.query.date) query.date = req.query.date;
    const logs = await Log.find(query).sort({ timestamp: -1 });
    res.json(logs);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.listen(PORT, () => console.log(`🚀 Server running on http://localhost:${PORT}`));