# StyleCraft

> Early project (2024): course submission for the CUDA Advanced Libraries course (PyTorch neural style transfer). Kept for reference; not maintained.

This repository contains the project submission by **Euisuh Jeong** for the CUDA Advanced Libraries course. 

This Python project leverages the power of deep learning and GPUs to perform image style transfer, a process where the artistic style of one image is applied to the content of another. Utilizing PyTorch and a pre-trained VGG-19 model, the program transforms images by merging the style of one image with the content of another. The script is designed to work efficiently on GPUs, making it suitable for handling high-resolution images. It features functions for image loading, preprocessing, and displaying results, providing a foundation for further customization and exploration in the field of artistic image manipulation. This project is ideal for those interested in computer vision, artificial intelligence, and creative applications of deep learning.

| Original | Style | Result |
|----------|-------|--------|
| <img src="assets/newjeans-omg.jpeg" height="200"/> | <img src="assets/les-demoiselles-davignon.jpeg" height="200"/> | <img src="assets/out1.jpeg" height="200"/> |



## Running the Code

To run the code, follow these steps:

1. **Install Requirements**: First, make sure you have all the required dependencies installed. You can install them using pip by running the following command in your terminal:

    ```
    pip install -r requirements.txt
    ```

2. **Run the Script**: Once you have installed the requirements, you can run the main script. Make sure to replace `<content_image_path>`, `<style_image_path>`, and `<output_path>` with the actual paths of your input image, style image, and desired output image respectively. Run the following command:

    ```
    python main.py <content_image_path> <style_image_path> <output_path>
    ```

    For example:

    ```
    python main.py assets/newjeans-omg.jpeg assets/les-demoiselles-davignon.jpeg result.jpeg
    ```

3. **Check the Output**: Once the script finishes running, you should find the styled image saved at the specified output path.

## Method

`main.py` follows the optimization-based style transfer of Gatys et al. (2016):

- Features come from the convolutional layers of a pre-trained VGG-19 (`torchvision`), with each max-pooling layer replaced by average pooling (kernel 2, stride 2).
- The output image starts as a copy of the content image and is the only thing optimized (Adam, lr 0.003, 300 iterations).
- Content loss: mean squared difference of `conv4_1` activations between the output and the content image.
- Style loss: mean squared difference of Gram matrices of the output and style image at `conv1_1` to `conv5_1`, with per-layer weights 1.0, 0.75, 0.2, 0.2, 0.2.
- The content image is resized to a shorter side of 512 px; the style image to half its shorter side. The device is CUDA if available, otherwise CPU.
- The saved image is the optimized tensor converted directly to PIL; the ImageNet normalization applied on load is not undone, so colors may differ from the inputs.

## Files

- `main.py` + `utils.py`: the working script and its image I/O helpers.
- `main1.py`: an earlier single-file copy of the same code with the helpers inlined (it also imports `matplotlib`, unused). It is not needed to run the project; use `main.py`.
- `assets/`: example content/style images and outputs.

## Reference

L. A. Gatys, A. S. Ecker, M. Bethge. *A Neural Algorithm of Artistic Style.* arXiv:1508.06576, 2016. https://arxiv.org/abs/1508.06576

## Notes

- `models.vgg19(pretrained=True)` uses an argument that newer torchvision versions deprecate in favor of `weights=`. It was not changed or re-run here.
- The first run downloads the VGG-19 ImageNet weights (a few hundred MB).

## License

MIT, see [LICENSE](LICENSE).
