import express from "express";
import bodyParser from "body-parser"; // (unused in this snippet—express.json() covers JSON bodies)
import fs from "fs";
import cors from "cors";
import multer from "multer";
import { prepareTrainingData } from "./prepareTrainingData.js";
import { exec } from "child_process";
import path from "path";

const app = express();
const port = 4000;

// Start HTTP server
app.listen(port, () => {
  console.log(`Server running on http://localhost:${port}`);
});

// Multer will store uploaded files under ./uploads/
const upload = multer({ dest: "uploads/" });

// Enable CORS so the frontend can call this backend from a different origin
app.use(cors());

// Parse JSON request bodies (for non-multipart routes)
app.use(express.json());

// -----------------------------
// /train: receive images + names, prepare dataset folders, run training script
// -----------------------------
app.post("/train", upload.any(), async (req, res) => {
  console.log("Received /train request");
  const imageMap = {}; // { personName: [{ path, originalname }, ...], ... }

  // Group uploaded files by person name using the index in the field name
  // e.g., field "images_0_1", name is in body["name_0"]
  req.files.forEach((file) => {
    const parts = file.fieldname.split("_");
    const personIndex = parts[1];
    const name = req.body[`name_${personIndex}`];

    if (!imageMap[name]) imageMap[name] = [];
    imageMap[name].push({ path: file.path, originalname: file.originalname });
  });

  // Create training_data/<personName>/... and copy files there
  await prepareTrainingData(imageMap);

  // Build and run the training command: python model/model.py <training_path> <num_classes>
  const trainingPath = path.resolve("training_data");
  const scriptPath = path.resolve("model", "model.py");
  const cmd = `python "${scriptPath}" "${trainingPath}" 5`;

  // Launch the training process as a child process
  exec(cmd, (error, stdout, stderr) => {
    if (error) {
      console.error("Training failed:", stderr);
      return res.status(500).json({ status: "fail", error: stderr });
    }
    console.log("Training output:", stdout);
    return res.json({ status: "success", output: stdout });
  });
});

// -----------------------------
// /download-model: send the trained weights file to the client
// -----------------------------
app.get("/download-model", (req, res) => {
  // Update this path if your training script saves the file elsewhere
  const modelPath = path.resolve("custom_weights.pth");

  if (!fs.existsSync(modelPath)) {
    return res
      .status(404)
      .json({ status: "fail", message: "Model file not found" });
  }

  // Trigger a file download with a friendly filename
  res.download(modelPath, "custom_weights.pth", (err) => {
    if (err) {
      console.error("Error sending file:", err);
      return res
        .status(500)
        .json({ status: "fail", error: "Failed to send file" });
    }
  });
});
