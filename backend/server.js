// server.js
require('dotenv').config();
const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');

const app = express();
app.use(cors());
app.use(express.json());

const MONGO_URI = process.env.MONGO_URI;
const PORT = process.env.PORT || 5000;

if (!MONGO_URI) {
  console.error('❌ MONGO_URI not set. Put it in a .env file.');
  process.exit(1);
}

mongoose.connect(MONGO_URI)
  .then(() => console.log('✅ MongoDB connected'))
  .catch(err => {
    console.error('❌ MongoDB connection error:', err);
    process.exit(1);
  });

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