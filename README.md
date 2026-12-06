# Traffic camera detection

Real-time object detection for a traffic camera. A web page sends video frames (camera, demo video or a video file)
over a WebSocket; a FastAPI server runs YOLOv8n with ONNX Runtime on the CPU and returns the boxes and the count per
class: person, bicycle, car, motorcycle, bus, truck, traffic light. The page draws the boxes on the frame.

The same container image runs on a laptop with Docker and on Azure Container Apps.

![The page with the demo video: boxes on the frame, the count per class, the speed](docs/images/page_demo.jpg)

*The page on Azure Container Apps with the button Demo video: 12 cars and a truck in the frame, 3 frames per second
across the network, 31 ms of detection on the server, 262 ms per round trip.*

## Other videos

The button Video file sends any video of the computer through the same detector.

![Motorbikes on a flyover in Ho Chi Minh City: 16 people and 8 motorcycles found](docs/images/page_saigon_crowd.jpg)

*Dense motorbike traffic on a flyover in Ho Chi Minh City, filmed from a motorbike: 16 people and 8 motorcycles in
the frame, 3.5 frames per second across the network, 33 ms of detection on the server, 283 ms per round trip.
Motorbikes hidden under the riders are often missed.*

<table>
  <tr>
    <td width="33%"><img src="docs/images/page_saigon_motorbikes.jpg" alt="Motorbikes in Ho Chi Minh City"></td>
    <td width="33%"><img src="docs/images/page_motorway_a40.jpg" alt="A motorway seen from a bridge"></td>
    <td width="33%"><img src="docs/images/page_cebu_night.jpg" alt="A street at night"></td>
  </tr>
  <tr>
    <td>Motorbikes in Ho Chi Minh City: the riders are found as person; motorbikes hidden under the riders are often
    missed.</td>
    <td>A motorway seen from a bridge, the view of a traffic camera: cars and trucks.</td>
    <td>A lit street at night in Cebu City: cars and pedestrians.</td>
  </tr>
</table>

## How it works

![The page and the server: one frame at a time over the WebSocket](docs/images/page_server_loop.png)

The page draws the newest video frame on a canvas 640 pixels wide, sends the frame as a JPEG over the WebSocket and
waits for the answer before the next frame, so a slow network lowers the frame rate instead of piling up frames.
(Numbers of the figure: the server on a laptop CPU.)

![Inside the detector: frame, letterbox, candidate boxes, non-maximum suppression](docs/images/detector_steps.jpg)

The detector scales the frame into the 384 x 640 input of the network with gray bands, keeps the candidate boxes with
a score above 0.25 for the seven traffic classes, then removes the overlapping boxes of the same class (IoU above 0.7).

## Files

| File | Role |
|---|---|
| `server.py` | FastAPI app: `GET /` (the page), `GET /health`, `POST /detect` (one image), WebSocket `/ws` (a stream of frames) |
| `detector.py` | YOLOv8n with ONNX Runtime: letterbox to 384 x 640, the network, non-maximum suppression per class |
| `yolov8n.onnx` | YOLOv8n trained on COCO, exported to ONNX with input 1 x 3 x 384 x 640 |
| `export_onnx.py` | the export of `yolov8n.onnx` (needs `ultralytics`, not needed to run the service) |
| `static/index.html`, `static/app.js` | the page: video source, one frame at a time to the server, boxes, counts, speed |
| `static/traffic.webm` | the demo video of the button Demo video |
| `requirements.txt` | the packages of the service (no PyTorch) |
| `Dockerfile` | `python:3.12-slim`, the packages, the code; uvicorn on port 8000 |

## Run on a PC/laptop

```
python -m venv .venv
.venv\Scripts\activate                 # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --port 8000
```

Then open http://localhost:8000 and press Demo video, Camera or Video file. Browsers open the camera on
`localhost` and on `https://` addresses only.

## The API

```
curl http://localhost:8000/health
curl -X POST http://localhost:8000/detect -F "file=@frame.jpg;type=image/jpeg"
```

`/detect` answers with JSON: `boxes` (label, score, box `[x1, y1, x2, y2]` in pixels of the image), `counts` (boxes per
class) and `ms` (the time of the detection on the server). The WebSocket `/ws` takes one JPEG frame per message and
answers each frame with the same JSON.

The environment variable `NUM_THREADS` sets the CPU threads of ONNX Runtime (2 in the Dockerfile).

## Run with Docker

```
docker build -t traffic:latest .
docker run -d --name traffic -p 8000:8000 traffic:latest
docker logs traffic
docker stop traffic
docker rm traffic
```

![docker image ls, docker run, docker ps and the health check in a terminal](docs/images/docker_run.png)

The image weighs 0.69 GB (no PyTorch inside); the container answers about 1.4 s after `docker run` on a laptop.

## Deploy on Azure Container Apps

With the Azure CLI (`az login`, extension `containerapp`) and Docker on the laptop. `<registry>`: a name of 5 to 50
lower-case letters and digits, unique on Azure. Choose a region that the subscription allows (`eastasia` below).

```
az group create --name traffic-rg --location eastasia
az acr create --resource-group traffic-rg --name <registry> --sku Basic
az acr update --name <registry> --admin-enabled true
az acr credential show --name <registry>              # the user name and the password of the registry

az acr login --name <registry>
docker tag traffic:latest <registry>.azurecr.io/traffic:latest
docker push <registry>.azurecr.io/traffic:latest

az containerapp up --name traffic --resource-group traffic-rg --location eastasia \
    --image <registry>.azurecr.io/traffic:latest --ingress external --target-port 8000 \
    --registry-server <registry>.azurecr.io --registry-username <registry> --registry-password <password>
az containerapp update --name traffic --resource-group traffic-rg --cpu 2 --memory 4Gi
az containerapp show --name traffic --resource-group traffic-rg --query properties.configuration.ingress.fqdn
```

The page then runs at `https://<fqdn>`. With no requests for a few minutes, the app drops to zero replicas; the next
request waits for a new replica (a cold start of several seconds).

![The page at the public HTTPS address of the container app](docs/images/azure_page.jpg)

Clean-up, when the demo is over (the registry is billed per day):

```
az group delete --name traffic-rg --yes
```

## Export the model again

```
pip install ultralytics
python export_onnx.py                  # downloads yolov8n.pt, writes yolov8n.onnx (input 384 x 640)
```

## Licences

- The code of this repository (`server.py`, `detector.py`, `export_onnx.py`, `static/index.html`, `static/app.js`,
  `Dockerfile`): Apache License 2.0, see `LICENSE`.
- YOLOv8n weights and the ONNX export `yolov8n.onnx`: Ultralytics, AGPL-3.0 (https://ultralytics.com/license); the
  Apache licence of this repository does not cover the model.
- `static/traffic.webm`: "Kruciĝo de stratoj Respubliko kaj Profsojuznaja (Tjumeno).webm" by RG72, Wikimedia Commons,
  CC BY-SA 4.0,
  https://commons.wikimedia.org/wiki/File:Kruci%C4%9Do_de_stratoj_Respubliko_kaj_Profsojuznaja_(Tjumeno).webm
- The screenshots in `docs/images` show frames of videos from Wikimedia Commons, under the licence of each video:
  - `page_demo.jpg`, `azure_page.jpg`, `detector_steps.jpg`: the video of RG72 above (CC BY-SA 4.0)
  - `page_saigon_crowd.jpg`, `page_saigon_motorbikes.jpg`: "Saigon traffic" by Karel Bilek, CC BY-SA 4.0,
    https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm
  - `page_motorway_a40.jpg`: "Motorway A40 - on bridge above the traffic" by Kathinka Engels, CC BY 3.0,
    https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm
  - `page_cebu_night.jpg`: "Traffic situation in Mango Avenue Cebu City" by Lady01v, CC BY-SA 4.0,
    https://commons.wikimedia.org/wiki/File:Traffic_situation_in_Mango_Avenue_Cebu_City.webm
