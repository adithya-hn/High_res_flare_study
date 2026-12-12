from pathlib import Path
import matplotlib.pyplot as plt
import sunpy.map

# Input and output folders
input_dir = Path("/media/adithya/Adi_disk4/High_res_flare/Event2_Jun04_24/data/hmi/HMI_45")
output_dir = Path("/media/adithya/Adi_disk4/High_res_flare/Event2_Jun04_24/results/sharp_45")
output_dir.mkdir(exist_ok=True)

# Loop through all FITS files
for fits_file in sorted(input_dir.glob("*.fits")):

    try:
        m = sunpy.map.Map(fits_file)

        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(projection=m)
        m.plot(axes=ax)
        ax.set_title(fits_file.stem)
        png_file = output_dir / f"{fits_file.stem}.png"
        plt.savefig(png_file, dpi=200, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved {png_file}")

    except Exception as e:
        print(f"Failed: {fits_file.name} -> {e}")