const express = require("express");
const router = express.Router();
const Search = require("../models/Search");

// Save search query
router.post("/", async (req, res) => {
  try {
    const search = new Search(req.body);
    await search.save();
    res.json({ success: true, data: search });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// Get all searches
router.get("/", async (req, res) => {
  const searches = await Search.find().sort({ timestamp: -1 });
  res.json(searches);
});

module.exports = router;
