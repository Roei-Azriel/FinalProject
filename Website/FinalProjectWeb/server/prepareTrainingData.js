import fs from "fs";
import path from "path";
import { promisify } from "util";
import fse from "fs-extra";

const copyFile = promisify(fs.copyFile);

/**
 * Prepares training data folders and copies the provided images into them.
 * @param {Object} imageMap - A mapping of person names to an array of uploaded files.
 * @param {string} baseDir - Base directory where the training folders will be created.
 */
export async function prepareTrainingData(imageMap, baseDir = "./training_data") {
  // Ensure the base directory exists
  await fse.ensureDir(baseDir);

  for (const [personName, files] of Object.entries(imageMap)) {
    const personDir = path.join(baseDir, personName);
    await fse.ensureDir(personDir);

    for (let i = 0; i < files.length; i++) {
      const { path: srcPath, originalname } = files[i];
      const ext = path.extname(originalname);
      const destPath = path.join(personDir, `${personName}${i + 1}${ext}`);
      await copyFile(srcPath, destPath);
    }
  }

  console.log("📂 Image folders are ready under:", baseDir);
}
