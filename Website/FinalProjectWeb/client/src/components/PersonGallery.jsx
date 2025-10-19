import React from "react";
import { ImageCard } from "./Card";

/**
 * Gallery component for a single person with their images
 * @param {Object} props
 * @param {{ name: string, images: File[] }} props.person - Information about the person
 * @param {(name: string, index: number) => void} props.onDeleteImage - Delete a specific image
 * @param {(name: string, files: FileList) => void} props.onAddImages - Add new images
 */
export function PersonGallery({ person, onDeleteImage, onAddImages }) {
  const handleFileChange = (e) => {
    const files = e.target.files;
    if (files && files.length > 0) {
      onAddImages(person.name, files);
      e.target.value = null; // Reset the file input
    }
  };

  return (
    <div className="person-section">
      <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
        <h2>{person.name}</h2>
        <label className="add-button">
          ➕ Add Images
          <input
            type="file"
            multiple
            accept="image/*"
            hidden
            onChange={handleFileChange}
          />
        </label>
      </div>

      <div className="gallery">
        {person.images.map((image, index) => (
          <ImageCard
            key={index}
            image={image}
            onDelete={() => onDeleteImage(person.name, index)}
          />
        ))}
      </div>
    </div>
  );
}
