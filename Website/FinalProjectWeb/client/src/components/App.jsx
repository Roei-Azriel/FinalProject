import React, { useState, useRef } from "react";
import { PersonGallery } from "./PersonGallery";
import "../styles.css";

function App() {

  // Current person name entered in the input
  const [currentName, setCurrentName] = useState("");
  // Files selected from the file input (images for the current person)
  const [currentFiles, setCurrentFiles] = useState([]);

  // List of all people and their images
  const [personList, setPersonList] = useState([]);

  // Ref to reset the file input after adding images
  const fileInputRef = useRef(null);

  // Add a new person or append images to an existing person
  const handleAddPerson = (name = currentName, images = currentFiles) => {
    // Require both a name and at least one image
    if (!name || images.length === 0) {
      alert("Please enter a name and select images");
      return;
    }

    // Check if this person already exists in the list
    const personExists = personList.find((p) => p.name === name);

    if (personExists) {
      // Update existing person: merge their old images with the new ones
      const updatedList = personList.map((p) =>
        p.name === name
          ? { ...p, images: [...p.images, ...images] } // copy all fields from p, replace images with merged array
          : p
      );
      setPersonList(updatedList);
    } else {
      // Add a new person entry
      const newPerson = { name, images };
      setPersonList([...personList, newPerson]);
    }

    // Reset input fields
    if (fileInputRef.current) fileInputRef.current.value = null;
    if (name === currentName) setCurrentName("");
    if (images === currentFiles) setCurrentFiles([]);
  };

  // Send data to the server and trigger model download
  const handleSubmit = async () => {
    const formData = new FormData();

    // Append all images and names to the form data
    personList.forEach((person, personIndex) => {
      person.images.forEach((file, imageIndex) => {
        formData.append(`images_${personIndex}_${imageIndex}`, file);
      });
      formData.append(`name_${personIndex}`, person.name);
    });

    try {
      // Send training request to the backend
      const response = await fetch("http://localhost:4000/train", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) throw new Error("Training request failed");

      const data = await response.json();
      console.log("Training output:", data.output);

      // After training – automatically download the model
      const downloadRes = await fetch("http://localhost:4000/download-model");
      if (!downloadRes.ok) throw new Error("Model download failed");

      const blob = await downloadRes.blob();
      const url = window.URL.createObjectURL(blob);

      // Trigger download of the file
      const a = document.createElement("a");
      a.href = url;
      a.download = "custom_weights.pth";
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);

      alert("Model trained and downloaded successfully");

    } catch (err) {
      console.error(err);
      alert("Error during submission or download");
    }
  };

  // Delete a specific image from a specific person
  const handleDeleteImage = (personName, imageIndex) => {
    const updatedList = personList
      .map((p) => {
        if (p.name !== personName) return p;

        // Remove the image with the matching index
        const updatedImages = p.images.filter((_, i) => i !== imageIndex);
        return { ...p, images: updatedImages };
      })
      // Remove people who no longer have any images
      .filter((p) => p.images.length > 0);

    setPersonList(updatedList);
  };

  // Add new files to an existing person
  const handleAddImagesToPerson = (personName, files) => {
    if (!files || files.length === 0) return;
    handleAddPerson(personName, Array.from(files));
  };

  return (
    <div className="app-wrapper">
      <div className="header">
        <h1>Custom Face Recognition System</h1>
      </div>

      {/* Input row for adding a new person */}
      <div className="form-row">
        <input
          type="text"
          placeholder="Person's name"
          value={currentName}
          onChange={(e) => setCurrentName(e.target.value)}
        />
        <input
          type="file"
          multiple
          accept="image/*"
          ref={fileInputRef}
          onChange={(e) => setCurrentFiles(Array.from(e.target.files))}
        />
        <button onClick={() => handleAddPerson()}>Add</button>
        <button onClick={handleSubmit} className="green-btn">Finish</button>
      </div>

      {/* Display a gallery for each person */}
      {personList.map((person, index) => (
        <PersonGallery
          key={index}
          person={person}
          onDeleteImage={handleDeleteImage}
          onAddImages={handleAddImagesToPerson}
        />
      ))}
    </div>
  );
}

export default App;
