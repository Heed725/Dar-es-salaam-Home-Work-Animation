# Dar es Salaam Home–Work Animation

A 34-second vertical map animation of a simulated weekday commute to **Posta** and **Kariakoo**. Blue stacks show travelers at home, white lights follow trips along mapped streets, and gold stacks grow as travelers arrive. The clock runs from 05:35 to 22:00 East Africa Time.

[Python source](animate_commute.py)

![Animated weekday commute through Posta and Kariakoo](assets/dar-es-salaam-rush-hour.gif)

## 1. Set up Python and FFmpeg

Use Python 3.10 or newer with the standard `venv` module. Install [FFmpeg](https://ffmpeg.org/download.html) with H.264 (`libx264`) support, add it to your PATH, and check that `ffmpeg -version` runs in your terminal.

Clone the repository and open its folder.

```bash
git clone https://github.com/Heed725/Dar-es-salaam-Home-Work-Animation.git
cd Dar-es-salaam-Home-Work-Animation
```

On Windows PowerShell, run these commands. They use the virtual environment directly, so activation is optional.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe animate_commute.py --preview --output output/dar_rush_hour.mp4
.\.venv\Scripts\python.exe animate_commute.py --output output/dar_rush_hour.mp4
```

On Linux or macOS, run these commands.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python animate_commute.py --preview --output output/dar_rush_hour.mp4
.venv/bin/python animate_commute.py --output output/dar_rush_hour.mp4
```

The preview writes four half-size PNGs for dawn, morning, midday, and evening. The full command writes `output/dar_rush_hour.mp4` at **1080 × 1920**, **30 fps**, with H.264 video and an original synthesized AAC soundtrack.

The first run needs internet access for the basemap, routes, and fonts. The script caches these assets in `.commute-cache/`. Keep that directory to reuse the assets on later runs. Use `--cache path/to/cache` to put them elsewhere. If a map or routing request fails, rerun the command after the service is available. It will reuse the valid downloads.

## 2. How the map is made

| Step | What the code does | Where to look |
| --- | --- | --- |
| Place the origins and destinations | Use 12 neighborhood anchors, Kariakoo Market, and Posta Mpya. All coordinates are in WGS 84 as `(longitude, latitude)`. | `ORIGINS`, `DESTINATIONS` |
| Build the basemap | Download Esri imagery and street tiles, convert lon–lat to Web Mercator pixels, and tilt and tint the mosaic to fit a vertical frame. | `mercator`, `project_tiles`, `map_background` |
| Route the trips | Request a route for each origin–destination pair using OSRM and OpenStreetMap roads. Query the two directions separately so one-way streets can change the route. Sample each route at equally spaced points for the moving lights. | `load_routes`, `load_route` |
| Create the simulated commuters | Assign weighted origins and destinations to 1,800 synthetic travelers. Generate departure times, trip durations, and end-of-shift times with a fixed random seed. | `make_population` |
| Draw each frame | Advance the time of day, calculate each traveler's state, round the three percentages so they sum to 100, and draw the stacks and lights with Pillow. | `weekday_minute`, `Renderer.frame`, `paint_stack`, `paint_traffic` |
| Export the reel | Generate the soundtrack with NumPy, then pass RGB frames and the audio to FFmpeg. | `make_music`, `render_video` |

The origin weights, destination shares, and trip schedules are assumptions for this animation. The percentages describe the simulated sample. The road routes are based on a driving network, and the particle speeds illustrate the modeled trips. Map coverage is tighter than the origin list, so some trips enter or leave the frame. New runs can differ visually from the original reel as map imagery, routing data, and fonts change.

## 3. Adapt it for another area

1. Replace `ORIGINS` and `DESTINATIONS` with the new lon–lat points. Match the weights to the order of those points and keep destination weights normalized. The bundled renderer is designed for two destinations.
2. Update `MAP_CENTER` and `PROJECTION` to frame the new terrain. Use `--preview` to spot overlaps and update the neighborhood labels, district callouts, and heading in `Renderer`.
3. Adjust the departures, travel times, and evening returns in `make_population`. Edit `weekday_minute` to give the morning and evening peaks more screen time.
4. Render the preview again, then export the MP4.

## Credits

- Visual inspiration from [GeoPanda’s New York rush-hour reel](https://www.instagram.com/reel/DgdT_mbMXPk/).
- [Esri World Imagery](https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9), with Vantor, Earthstar Geographics, and the GIS User Community.
- [Esri World Dark Gray Base](https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer), with HERE, Garmin, and [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
- Route geometry from [OSRM](https://project-osrm.org/) using OpenStreetMap data.
- Inter, Barlow Condensed, and IBM Plex Mono from [Google Fonts](https://fonts.google.com/).
