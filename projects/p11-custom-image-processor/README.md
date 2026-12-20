# P11 – Custom Image Processor

## 1. Project Overview

This project demonstrates a collection of basic digital image-processing operations using Python and OpenCV.

The application takes an input image and applies different transformations to demonstrate how image appearance and visual information can be modified.

## 2. Objectives

- Understand basic image-processing techniques.
- Adjust image brightness and contrast.
- Apply grayscale conversion and Gaussian blur.
- Detect image edges using the Canny algorithm.
- Apply gamma correction.
- Save processed images for comparison.

## 3. Technologies Used

- Python
- OpenCV
- NumPy

## 4. Input Image

The project uses a computer-generated sample image containing colored geometric shapes.

Input file: `images/sample.jpg`

## 5. Implemented Operations

| Operation | Description |
|---|---|
| Brightness | Increases image brightness. |
| Contrast | Enhances differences between light and dark areas. |
| Grayscale | Converts the image into shades of gray. |
| Gaussian Blur | Reduces image details and smooths the image. |
| Canny Edge Detection | Identifies edges and boundaries. |
| Gamma Correction | Adjusts image brightness using a gamma transformation. |

## 6. Results

The program successfully generated six processed images.

### Brightness Adjustment
![Brightness](output/brightness.jpg)

### Contrast Adjustment
![Contrast](output/contrast.jpg)

### Grayscale Conversion
![Grayscale](output/grayscale.jpg)

### Gaussian Blur
![Blurred](output/blurred.jpg)

### Canny Edge Detection
![Edges](output/edges.jpg)

### Gamma Correction
![Gamma Correction](output/gamma_corrected.jpg)

## 7. How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Generate the sample image:

```bash
python generate_sample.py
```

Run the image processor:

```bash
python image_processor.py
```

The processed images will be saved in the `output` folder.

## 8. Limitations

- The application processes one predefined input image.
- Processing parameters are fixed in the source code.
- The application does not currently include an interactive graphical interface.
- The sample image is computer-generated.

## 9. Future Improvements

- Add sliders for interactive brightness and contrast adjustment.
- Allow users to upload their own images.
- Add more filters and image-enhancement techniques.
- Develop a graphical user interface.

## 10. Conclusion

This project demonstrates several fundamental image-processing techniques using OpenCV. It provides practical experience with image enhancement, filtering, grayscale conversion, edge detection, and gamma correction.