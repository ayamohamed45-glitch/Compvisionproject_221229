# P10 – HDR Image Fusion

## 1. Project Overview

This project demonstrates image fusion by combining three images of the same scene captured at different exposure levels. The goal is to produce a single image that preserves visible details across bright and dark regions.

The project uses OpenCV's exposure fusion technique (Mertens method).

## 2. Objectives

- Understand the concept of exposure differences.
- Combine underexposed, normally exposed, and overexposed images.
- Apply image fusion using OpenCV.
- Produce and save a final fused image.

## 3. Technologies Used

- Python
- OpenCV
- NumPy

## 4. Input Images

Three exposure variations of the same computer-generated scene were used:

| Image | Description |
|---|---|
| `underexposed.jpg` | Dark exposure |
| `normal.jpg` | Normal exposure |
| `overexposed.jpg` | Bright exposure |

The input images were generated programmatically for demonstration purposes.

## 5. Methodology

The project follows these steps:

1. Load the three exposure images.
2. Combine them using OpenCV's Mertens exposure fusion method.
3. Convert the fused floating-point result into an 8-bit image.
4. Save the final output as `hdr_result.jpg`.

## 6. Results

The program successfully generated the fused image.

![HDR Fusion Result](output/hdr_result.jpg)

**Output file:** `output/hdr_result.jpg`

## 7. How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the exposure generator:

```bash
python generate_exposures.py
```

Run the fusion program:

```bash
python hdr_fusion.py
```

The final image will be saved inside the `output` folder.

## 8. Limitations

- The input images are computer-generated rather than real camera photographs.
- The project uses exposure fusion, not full radiance-map HDR reconstruction.
- The results have not been evaluated using objective image-quality metrics.

## 9. Future Improvements

- Test the method using real photographs taken at different exposure levels.
- Explore HDR radiance-map reconstruction.
- Compare different exposure fusion and tone-mapping methods.
- Evaluate the output using image-quality metrics.

## 10. Conclusion

This project demonstrates how multiple exposure images can be combined into one image using OpenCV's Mertens exposure fusion method. It provides a practical introduction to image fusion and exposure handling.