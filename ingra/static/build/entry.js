// Bundled into ../vendor/viz.bundle.js so the page works offline and on static hosting
// with one copy of three.js.  Rebuild: npm i && npm run build
import ForceGraph3D from '3d-force-graph';
import * as THREE from 'three';
import SpriteText from 'three-spritetext';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
window.IngraViz = { ForceGraph3D, THREE, SpriteText, UnrealBloomPass };
