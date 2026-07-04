from nilearn import image
import matplotlib.pyplot as plt

# Replace with your actual NIfTI file path
file_path = 'data/tmprjhptfts.nii'  # or 'your_file.nii'

# Load the NIfTI imagez
img = image.load_img(file_path)

# Get the 3D or 4D array data and print its shape
data = img.get_fdata()
print("Image shape:", data.shape)


# Choose a middle axial slice (along z-axis)

for z_idx in [5,10,15,20,25,30,35,40,45]:

    slice_data = data[:, :, z_idx]

    # Print shape of the slice
    print("Slice shape:", slice_data.shape)  # (46, 55)

    # Visualize it
    plt.imshow(slice_data.T, cmap='gray', origin='lower')
    plt.title(f'Axial slice at z={z_idx}')
    plt.axis('off')
    plt.savefig(f'data/tmprjhptfts_slice{z_idx}.png')
    plt.show()