const mongoose = require("mongoose");

const searchSchema = new mongoose.Schema({
  engine: String,       // Google, Bing, etc.
  query: String,        // extracted search text
  url: String,          // full search URL
  timestamp: { type: Date, default: Date.now },
});

module.exports = mongoose.model("Search", searchSchema);
