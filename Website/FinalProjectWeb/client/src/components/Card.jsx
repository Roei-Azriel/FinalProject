import React, { useEffect, useState } from "react";

/**
 * Component for displaying an image with a delete button
 * @param {Object} props
 * @param {File} props.image - Image file to display
 * @param {() => void} props.onDelete - Function to delete the image
 */
export function ImageCard({ image, onDelete }) {
  const [previewUrl, setPreviewUrl] = useState("");

  useEffect(() => {
    const url = URL.createObjectURL(image);
    setPreviewUrl(url);

    return () => {
      URL.revokeObjectURL(url); // Clean up memory when the URL is no longer needed
    };
  }, [image]);

  return (
    <div className="image-card">
      <img src={previewUrl} alt="Preview" />
      <button onClick={onDelete}>🗑️ Delete Image</button>
    </div>
  );
}
