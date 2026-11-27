/* Machine Learning visuals, part D: semi- and self-supervised learning, reinforcement learning,
 * and real-world applications. Every number on screen is computed here. The application scenes use
 * two public scikit-learn datasets embedded below (breast-cancer test-set probabilities from a
 * logistic regression, and three columns of the diabetes dataset). */
(function () {
  "use strict";
  const R = window.ASCII.register, { ml, clamp, lerp, ease, fmt } = window.VIZ;
  const ML = "02_Machine_Learning/";
  const CL = ["blue", "orange", "purple", "green", "red", "faint"];
  const byK = (cuts) => (S, k) => { let p = 0; cuts.forEach((c, i) => { if (k >= c) p = i; }); return p; };
  const pct = (v) => (100 * v).toFixed(1) + "%";
  const sum = (a) => a.reduce((s, v) => s + v, 0);
  const softmax = (z) => { const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), s = sum(e); return e.map((v) => v / s); };
  const moons = (r, n, sd = 0.06) => Array.from({ length: n }, (_, i) => {
    const c = i % 2, a = Math.PI * r();
    const x = c ? 0.5 + 0.28 * (1 - Math.cos(a)) - 0.14 : 0.36 + 0.28 * Math.cos(a);
    const y = c ? 0.53 - 0.28 * Math.sin(a) : 0.4 + 0.28 * Math.sin(a);
    return [clamp(x - 0.08 + r.normal() * sd, 0.02, 0.98), clamp(y + r.normal() * sd, 0.02, 0.98), c];
  });
  const nn1 = (pool, p) => { let b = null, bd = Infinity; pool.forEach((q) => { const d = (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2; if (d < bd) { bd = d; b = q; } }); return b; };
  // test-set probabilities of malignancy from a scaled logistic regression (171 patients): [p, label]
  const BC_TEST = [[0.0,0],[0.0073,0],[0.0022,0],[1.0,1],[0.0676,0],[0.9963,1],[0.0244,0],[0.3774,0],[0.0187,0],[0.0351,0],[0.0001,0],[0.9932,1],[1.0,1],[0.0018,0],[0.0013,0],[0.009,0],[0.0005,0],[0.9058,1],[0.0,0],[0.0008,0],[1.0,1],[1.0,1],[0.5998,0],[0.0,0],[0.0002,0],[0.0193,0],[1.0,1],[0.0,0],[0.2126,0],[0.0001,0],[0.0118,0],[1.0,1],[0.3055,0],[0.0002,0],[0.0631,0],[0.9978,1],[0.0001,0],[0.0009,0],[1.0,1],[0.2911,0],[0.0002,0],[0.0007,0],[0.0267,0],[0.0015,0],[0.9982,1],[0.0024,0],[0.0268,0],[0.9998,1],[0.0022,0],[0.0,0],[1.0,1],[0.6246,0],[1.0,1],[0.0211,0],[1.0,1],[0.9985,1],[0.0454,0],[0.991,1],[0.053,0],[0.0001,0],[0.9995,1],[0.0076,0],[0.0001,0],[0.0008,0],[0.0071,0],[0.1012,1],[0.0148,0],[0.0002,0],[0.0062,0],[0.7154,1],[0.0,0],[0.0,0],[0.0002,0],[0.9999,1],[0.0069,0],[0.0318,1],[0.0325,0],[0.0165,0],[0.2843,0],[0.1337,1],[0.0001,0],[0.7833,1],[0.0005,0],[0.0,0],[0.4042,0],[0.0178,0],[0.003,0],[0.0584,0],[0.0,0],[0.0004,0],[0.9997,1],[0.0432,0],[0.0026,0],[0.0014,0],[0.4507,0],[0.0277,0],[0.002,0],[1.0,1],[0.0006,0],[0.0001,0],[0.0001,0],[0.3762,0],[0.0106,0],[0.0196,0],[1.0,1],[0.0,0],[1.0,1],[0.0004,0],[0.9981,1],[1.0,1],[0.9997,1],[0.0699,0],[0.0,0],[0.9967,1],[1.0,1],[0.9943,1],[0.5577,1],[0.0018,0],[1.0,1],[0.0237,0],[0.5428,0],[1.0,1],[0.9872,1],[1.0,1],[0.0033,0],[1.0,1],[1.0,1],[0.9992,1],[0.0119,0],[0.8999,1],[0.0,0],[1.0,1],[0.0156,0],[0.0,0],[0.1197,0],[1.0,1],[0.9999,1],[0.9999,1],[0.3673,0],[0.0029,0],[1.0,1],[0.0005,0],[0.4545,1],[0.0002,0],[1.0,1],[0.0004,0],[0.0022,0],[0.9968,1],[1.0,1],[0.0001,0],[1.0,1],[0.9964,1],[0.0008,0],[0.0,0],[0.0001,0],[1.0,1],[0.9808,1],[0.9999,1],[1.0,1],[0.5003,0],[0.012,0],[0.9974,1],[0.0001,0],[0.0,0],[0.0837,0],[0.9995,1],[1.0,1],[0.0082,0],[1.0,1],[1.0,1],[0.0,0]];
  // scikit-learn diabetes dataset, 442 patients: [bmi, blood pressure, s5, progression after one year]
  const DIABETES = [[32.1,101.0,4.8598,151],[21.6,87.0,3.8918,75],[30.5,93.0,4.6728,141],[25.3,84.0,4.8903,206],[23.0,101.0,4.2905,135],[22.6,89.0,4.1897,97],[22.0,90.0,3.9512,138],[26.2,114.0,4.2485,63],[32.1,83.0,4.4773,110],[30.0,85.0,5.3845,310],[18.6,97.0,3.9512,101],[28.0,85.0,3.5835,69],[23.7,92.0,4.3041,179],[26.2,97.0,5.0626,185],[24.0,91.0,4.2905,118],[24.7,118.0,5.037,171],[30.3,109.0,5.2149,166],[27.5,111.0,4.9416,144],[25.4,84.0,4.4427,97],[24.7,83.0,4.5433,168],[21.1,82.0,4.5109,68],[24.3,95.0,3.8501,49],[26.0,92.0,3.9703,68],[32.0,103.7,6.107,245],[29.7,88.0,4.3567,184],[25.2,83.0,4.852,202],[19.2,87.0,4.1744,137],[31.9,83.0,4.4659,85],[24.4,73.0,4.6347,131],[25.8,113.0,5.2933,283],[30.5,89.0,4.3438,129],[20.3,71.0,4.2341,59],[38.0,103.0,4.6444,341],[21.7,94.0,4.4427,87],[20.5,78.0,3.989,65],[23.5,80.3,4.8752,102],[28.5,110.0,5.2417,265],[27.4,78.0,4.8283,276],[33.0,123.0,5.425,252],[27.7,73.0,4.852,90],[25.6,101.0,4.7791,100],[20.1,63.0,4.0943,55],[25.4,90.3,4.5326,61],[24.2,74.0,4.1744,92],[32.7,97.0,4.9972,259],[23.1,104.0,4.4773,53],[25.3,85.0,4.5539,190],[19.6,78.0,4.4427,142],[22.5,98.0,3.989,75],[27.7,93.0,5.0304,142],[25.7,99.0,4.4067,155],[27.9,103.0,4.6151,225],[25.5,93.0,4.4427,59],[24.9,115.0,4.2767,104],[28.7,97.0,4.1897,182],[21.8,84.0,3.912,128],[30.2,87.0,5.0106,52],[20.5,80.0,4.0254,37],[20.4,105.0,4.6347,170],[24.0,98.0,5.0626,170],[26.0,83.0,4.0775,61],[26.8,79.0,5.0434,144],[25.7,83.0,3.7377,52],[22.9,77.0,4.3041,128],[24.0,83.0,4.4308,71],[24.1,112.0,5.1059,163],[24.7,85.0,4.6444,150],[25.0,89.7,4.5109,97],[23.6,83.0,4.4998,160],[22.1,93.0,4.0775,178],[19.9,91.0,3.9512,48],[29.5,131.0,4.9345,270],[26.0,91.0,5.5683,202],[24.5,94.0,4.585,111],[26.6,111.0,4.6821,85],[23.5,87.0,4.7095,42],[29.0,115.0,4.3041,170],[23.0,73.0,3.8286,200],[21.0,88.0,5.112,252],[22.9,87.0,3.8918,113],[27.5,107.0,4.92,143],[24.3,86.0,4.5747,51],[23.1,87.0,3.8712,52],[27.3,81.0,4.4659,210],[22.7,65.3,3.8918,65],[33.0,95.0,4.1897,141],[19.4,83.0,3.5835,55],[25.8,98.0,5.112,134],[22.6,75.0,4.2627,42],[21.9,89.0,4.3694,111],[24.0,83.0,3.8501,98],[31.2,79.0,5.0499,164],[26.8,123.0,4.7791,48],[20.4,65.0,4.2767,96],[24.8,91.0,4.1897,90],[21.0,71.0,4.654,162],[27.3,109.0,5.3083,150],[34.6,87.3,4.6728,279],[25.9,91.0,4.5747,92],[20.4,98.0,4.7707,83],[28.0,88.0,5.0499,128],[22.2,113.0,4.3041,102],[29.0,90.0,4.585,302],[30.2,98.0,4.5218,198],[32.4,94.0,3.9703,95],[23.4,83.0,4.5218,53],[19.3,82.0,3.989,134],[31.0,78.7,4.0604,144],[30.6,103.3,5.1417,232],[25.5,95.3,4.3567,81],[23.4,88.0,3.2581,104],[26.8,87.0,4.382,59],[28.3,87.0,4.382,246],[27.7,113.0,5.1533,297],[36.6,113.0,5.7301,258],[26.5,93.0,5.5607,229],[31.8,115.0,4.8828,275],[24.4,120.0,5.5094,281],[25.4,102.0,4.8675,179],[22.0,94.0,4.9416,200],[26.8,98.0,4.2047,200],[28.0,101.0,4.8598,173],[33.9,101.0,4.9972,180],[29.6,94.3,4.8122,84],[28.6,97.0,4.4659,121],[25.6,94.0,5.5255,161],[20.7,87.0,3.6109,99],[26.2,91.0,4.6913,109],[20.6,87.0,4.3041,115],[27.9,96.0,5.0689,268],[35.3,125.0,4.8903,274],[19.9,75.0,4.1271,158],[24.4,92.0,4.4998,107],[21.4,83.0,3.8501,83],[30.4,85.0,4.3438,103],[31.6,84.0,5.1985,272],[18.8,78.0,3.912,85],[31.0,123.0,4.8283,280],[36.7,117.0,4.9488,336],[32.1,110.0,5.2417,281],[27.7,107.0,4.2767,118],[30.8,81.0,5.1358,317],[27.5,106.0,5.1417,235],[26.9,92.0,4.1897,60],[30.7,90.0,4.7095,174],[38.3,113.0,4.4659,259],[31.9,95.0,4.804,178],[35.0,89.0,4.9273,128],[27.8,89.0,4.3041,96],[25.9,81.0,5.3132,126],[32.9,102.0,4.4308,288],[26.0,93.0,4.5433,88],[26.3,115.0,4.9345,292],[22.3,113.0,4.2627,71],[28.3,93.0,4.7362,197],[32.0,109.0,5.0562,186],[25.4,95.0,4.4067,25],[23.3,89.3,4.7536,84],[20.3,74.3,4.3041,96],[30.4,120.0,5.1059,195],[20.6,73.0,4.2485,53],[32.3,115.0,5.4723,217],[29.2,73.0,4.3041,172],[33.1,117.0,4.382,131],[24.6,101.0,4.8363,214],[20.2,81.0,4.0254,59],[20.8,84.0,3.7842,70],[32.8,105.7,5.4931,220],[31.9,94.0,5.3982,268],[23.9,109.0,6.107,152],[24.5,84.0,3.5835,47],[22.1,66.0,4.0775,74],[33.0,97.0,5.4467,295],[19.0,93.0,4.4427,101],[27.3,82.0,4.8283,151],[22.8,87.0,4.3438,127],[28.2,106.0,4.6052,237],[28.9,87.3,5.4337,225],[25.6,87.0,4.1109,81],[24.9,91.0,4.7958,151],[26.8,105.0,4.8203,107],[22.4,79.0,4.3567,64],[26.9,111.0,4.8122,138],[23.1,113.0,4.8122,185],[28.6,88.0,5.0499,265],[24.7,97.0,5.3799,101],[30.3,89.0,5.1591,137],[21.3,87.0,3.6889,143],[26.1,109.0,4.625,141],[20.2,95.0,4.4188,79],[25.2,103.0,4.8978,292],[22.5,82.0,4.7536,178],[23.5,97.0,4.3175,91],[25.9,76.0,5.0752,116],[20.9,104.0,4.6634,86],[28.7,99.0,4.7274,122],[22.1,85.0,4.2767,72],[26.7,115.0,4.7875,129],[31.4,87.0,3.8286,142],[22.2,104.7,5.6276,90],[21.0,92.3,4.3307,158],[21.2,90.0,4.0604,39],[26.5,105.0,5.5683,196],[29.2,110.0,4.92,222],[27.0,103.0,4.6634,277],[30.7,99.0,5.3375,99],[28.8,92.0,4.7449,196],[30.6,103.0,5.1475,202],[30.1,117.0,4.625,155],[24.7,114.0,4.5109,77],[27.7,99.0,4.2767,191],[29.8,101.0,4.3944,70],[26.7,105.0,4.6347,73],[19.8,88.0,4.3944,49],[23.3,88.0,4.2047,65],[35.1,123.0,5.0434,263],[29.7,109.0,5.1417,248],[29.3,124.0,5.0106,296],[20.3,83.0,4.7185,214],[22.5,89.0,4.654,185],[22.7,93.0,3.5264,78],[22.8,87.0,4.654,93],[24.0,107.0,4.654,252],[24.2,76.0,4.4427,150],[20.2,62.0,4.2485,77],[29.4,109.0,5.3327,208],[22.1,87.0,4.2047,77],[23.6,111.3,4.2195,108],[25.2,77.0,4.3438,160],[24.9,86.0,4.382,53],[33.0,78.0,5.193,220],[23.5,101.0,4.7449,154],[26.4,91.3,4.9053,259],[29.8,80.0,4.3567,90],[30.0,108.0,5.3471,246],[25.0,111.7,4.585,124],[27.0,105.0,5.0876,67],[20.0,74.7,4.1109,72],[25.5,112.0,4.7622,257],[28.2,91.0,5.366,262],[33.3,114.0,5.0106,275],[25.6,96.0,4.3175,177],[24.2,88.0,3.7842,71],[22.1,98.0,4.1589,47],[31.4,89.0,4.1589,187],[23.1,86.0,4.0943,125],[23.4,76.7,5.1358,78],[18.8,83.0,4.5218,51],[30.8,112.0,5.3423,258],[32.0,110.0,5.4116,215],[31.6,116.0,5.4723,303],[35.5,120.0,5.5683,243],[31.9,78.3,4.5951,91],[29.5,97.0,5.0239,150],[31.6,117.0,5.9584,310],[20.3,93.0,4.6052,153],[41.3,81.0,4.9488,346],[21.2,102.0,4.585,63],[24.1,82.3,4.2341,89],[23.0,107.0,4.1589,50],[25.6,78.0,3.7612,39],[22.5,125.0,4.4998,103],[38.2,123.0,5.0239,308],[19.2,81.0,3.8501,116],[29.0,85.0,3.989,145],[24.0,89.7,4.804,74],[20.6,98.0,3.6889,45],[26.3,70.0,4.8978,115],[34.6,115.0,4.9628,264],[23.4,87.0,4.5109,87],[29.2,119.0,4.7362,202],[27.2,107.0,4.4427,127],[27.0,78.3,4.4427,182],[24.5,108.0,5.8081,241],[24.1,105.0,4.8122,66],[25.3,98.0,4.7622,94],[28.8,113.0,5.273,283],[20.9,95.0,4.4067,64],[23.0,70.0,4.654,102],[24.1,96.0,4.4659,200],[28.1,106.0,4.8203,265],[18.0,78.0,4.9053,94],[25.9,93.0,4.5433,230],[21.5,85.0,3.8918,181],[24.3,103.0,4.6728,156],[24.5,90.0,5.2983,233],[21.3,72.0,4.4308,60],[25.8,90.0,4.9972,219],[24.8,101.0,3.8712,80],[31.5,83.0,5.3132,68],[33.5,102.0,4.9698,332],[28.1,113.0,5.2781,248],[24.3,85.3,3.9512,84],[35.0,98.3,4.0431,200],[23.5,93.0,3.8286,55],[30.0,83.0,4.8203,85],[20.7,83.0,4.0254,89],[25.6,76.0,3.9318,31],[22.9,81.0,4.3041,129],[25.1,90.0,4.3567,83],[33.2,82.7,5.112,275],[24.1,110.0,4.4067,65],[29.5,104.3,4.9836,198],[29.6,122.0,5.451,236],[22.8,110.0,4.3944,253],[22.7,83.0,4.8363,124],[26.2,101.0,4.2047,44],[23.5,96.0,4.8978,172],[22.1,85.0,3.9703,114],[26.5,94.0,4.9345,142],[32.4,105.0,4.4427,109],[30.1,78.0,4.7791,180],[24.2,93.0,4.2195,144],[31.3,110.0,5.247,163],[30.1,91.0,4.5109,147],[24.5,79.0,4.5218,97],[27.7,95.0,5.4638,220],[23.2,110.7,4.9127,190],[27.0,102.0,4.7449,109],[26.8,108.0,4.9558,191],[29.2,93.0,5.0039,122],[31.2,117.7,5.7236,230],[32.1,112.7,6.1048,242],[25.7,109.0,6.0568,248],[26.9,98.0,5.366,249],[31.4,75.3,5.5683,192],[25.6,85.0,4.9698,131],[37.0,103.0,4.6347,237],[32.6,77.0,4.625,78],[21.2,94.0,4.4543,135],[29.2,107.0,4.382,244],[24.0,84.0,4.1897,199],[36.1,117.0,5.2679,270],[25.8,103.0,4.9628,164],[22.0,88.0,3.9512,72],[21.9,91.0,4.0775,96],[34.3,84.0,5.5294,306],[25.2,115.0,4.7005,91],[23.3,85.0,4.3944,214],[25.7,80.0,5.118,95],[25.1,133.0,4.2485,216],[31.9,111.0,4.3694,263],[28.4,111.0,4.382,178],[28.1,121.0,4.0073,113],[25.3,83.0,4.7185,200],[26.1,85.0,4.6347,139],[28.0,104.0,5.3279,139],[23.6,73.0,4.6821,88],[24.5,93.0,4.5218,148],[21.0,82.0,3.9703,88],[32.0,126.0,5.4116,243],[22.6,85.0,4.0073,71],[19.7,81.0,4.4188,77],[21.2,84.0,6.0936,109],[30.6,101.0,5.4553,272],[25.5,99.0,4.2767,60],[23.3,90.0,4.3307,54],[31.0,100.0,5.1874,221],[18.5,87.0,3.7377,90],[26.9,104.0,4.804,311],[28.3,101.0,4.7875,281],[25.7,103.0,3.8501,182],[36.1,115.0,4.6821,321],[24.1,94.7,4.852,58],[25.8,89.0,4.804,262],[22.8,91.0,4.9836,206],[39.1,90.0,5.4205,233],[42.2,99.0,5.0106,242],[26.6,99.0,5.5797,123],[29.9,83.0,4.585,167],[21.0,78.0,3.9703,63],[25.5,109.0,5.9506,197],[24.2,90.0,4.5218,71],[25.4,93.0,4.1744,168],[23.2,75.0,4.6347,140],[26.1,126.0,4.9488,217],[32.7,93.0,5.1475,121],[27.3,100.0,4.7449,235],[26.6,93.0,4.8903,245],[22.8,101.0,4.1271,40],[28.8,111.7,4.0775,52],[18.1,73.0,4.4998,104],[32.0,88.0,5.7838,132],[23.7,92.0,4.4427,88],[23.6,96.0,4.9053,69],[24.6,109.0,4.3567,219],[22.6,90.0,4.3041,72],[27.8,73.0,3.4965,201],[24.1,111.0,4.9345,110],[26.5,70.0,4.1897,51],[32.8,112.0,5.7746,277],[19.9,76.0,3.6636,63],[23.6,94.0,4.1897,118],[22.1,82.0,4.2047,69],[28.1,111.0,6.0684,273],[26.5,86.0,4.9904,258],[23.5,88.0,3.5835,43],[26.0,85.7,5.037,198],[27.8,85.0,5.1358,242],[28.5,109.0,5.0752,232],[30.6,121.0,4.2627,175],[22.2,78.0,4.1744,93],[23.3,88.0,4.8122,168],[35.4,93.0,5.3181,275],[31.4,115.0,4.3438,293],[37.8,119.0,5.0434,281],[18.9,70.0,4.0254,72],[35.0,79.3,4.1109,140],[21.7,126.0,5.2781,189],[25.3,111.0,4.9767,181],[23.8,97.0,5.366,209],[31.8,82.0,4.0775,136],[34.3,113.0,4.7095,261],[26.3,87.0,4.2485,113],[27.0,93.3,5.2417,131],[27.2,80.0,4.804,174],[33.8,123.3,4.3175,257],[33.0,73.0,4.1271,55],[24.1,87.0,4.4067,84],[21.3,79.0,3.8286,42],[23.0,94.7,4.2767,146],[27.9,101.0,5.1874,212],[33.6,110.0,5.0876,233],[22.7,103.0,4.8122,91],[27.4,89.0,4.9053,111],[22.6,71.0,4.4188,152],[23.2,107.3,5.0304,120],[26.9,93.0,4.1431,67],[34.6,120.0,5.366,310],[23.3,88.0,4.3567,94],[21.1,80.0,4.5326,183],[23.5,101.0,4.4773,66],[31.5,93.0,5.2523,173],[20.8,86.0,4.0775,72],[26.5,97.0,4.1431,49],[24.2,83.0,4.2195,64],[19.5,80.0,3.9703,48],[28.2,112.0,4.9836,178],[24.9,75.0,4.4427,104],[24.9,99.7,4.1271,132],[30.0,95.0,5.1299,220],[19.6,71.0,4.5951,57]];

  // ======================================================== SEMI-SUPERVISED 1. Self-training
  R({
    id: "ml-self-training", svg: true, group: "Machine Learning", title: "Self-training: the model labels its own most confident guesses",
    link: ML + "10_Semi_Self_Supervised_Learning/01_Self_Training_and_Pseudo_Labelling/", steps: 56, rate: 4, seed: 6,
    params: [{ id: "add", label: "points pseudo-labelled per round", min: 5, max: 60, step: 5, value: 10 }],
    phases: [
      { name: "Only 6 labels", text: "200 points, but only <b>6 have labels</b> (big dots, 3 at the outer tip of each moon). A 1-nearest-neighbour model trained on those 6 draws the background colour: it cuts straight across the two moons." },
      { name: "Pseudo-label the confident ones", text: "Each round, the model labels the unlabelled points it is <b>most sure about</b> (much closer to one class than the other) and adds them to the training set as <b>pseudo-labels</b> (rings). Then it retrains." },
      { name: "Labels spread along the moons", text: "Confident guesses sit next to known points, so labels creep along each moon. Compare the test accuracy with the 6-label model. Adding too many per round lets early mistakes spread too." },
    ],
    phase: byK([0, 6, 30]),
    init(S, r) {
      S.pts = moons(r, 200, 0.06); S.test = moons(r, 400, 0.06);
      const tip = (c) => S.pts.filter((p) => p[2] === c).sort((a, b) => (c ? b[0] - a[0] : a[0] - b[0])).slice(0, 3), lab = [...tip(0), ...tip(1)];
      S.pool0 = lab.map((p) => [p[0], p[1], p[2]]);
      const rounds = []; let pool = S.pool0.slice(), left = S.pts.filter((p) => !lab.includes(p));
      for (let t = 0; t < 12; t++) {
        rounds.push({ pool: pool.slice() });
        if (!left.length) continue;
        const sc = left.map((p) => { const d = [0, 1].map((c) => Math.sqrt(Math.min(...pool.filter((q) => q[2] === c).map((q) => (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2)))); return { p, c: d[0] < d[1] ? 0 : 1, conf: Math.abs(d[0] - d[1]) / (d[0] + d[1]) }; });
        sc.sort((a, b) => b.conf - a.conf);
        const take = sc.slice(0, S.params.add);
        pool = pool.concat(take.map((t2) => [t2.p[0], t2.p[1], t2.c, 1]));
        left = left.filter((p) => !take.some((t2) => t2.p === p));
      }
      rounds.push({ pool: pool.slice() });
      const acc = (pl) => ml.mean(S.test.map((p) => +(nn1(pl, p)[2] === p[2])));
      rounds.forEach((rd) => { rd.acc = acc(rd.pool); rd.wrong = rd.pool.filter((q) => q[3] && S.pts.some((p) => p[0] === q[0] && p[1] === q[1] && p[2] !== q[2])).length; });
      S.rounds = rounds;
    },
    rd(k) { return k < 6 ? 0 : Math.min(12, Math.floor((k - 6) / 4) + 1); },
    readouts(S, k) { const rd = S.rounds[this.rd(k)]; return [["round", this.rd(k)], ["labelled + pseudo-labelled", rd.pool.length], ["wrong pseudo-labels", rd.wrong], ["test accuracy, 6 labels only", pct(S.rounds[0].acc)], ["test accuracy now", pct(rd.acc)]]; },
    draw(V, S, k) {
      const rd = S.rounds[this.rd(k)], P = V.plot({ x: 40, y: 14, w: 330, h: 320 }).axes({ grid: false });
      P.heat((x, y) => [CL[nn1(rd.pool, [x, y])[2]], 0.13], 30, 30);
      S.pts.forEach((p) => V.dot(P.X(p[0]), P.Y(p[1]), 2.6, "faint", { opacity: 0.6 }));
      rd.pool.forEach((q) => { if (q[3]) V.circle(P.X(q[0]), P.Y(q[1]), 4.2, CL[q[2]], { ring: true, w: 1.6 }); });
      S.pool0.forEach((q) => V.dot(P.X(q[0]), P.Y(q[1]), 7, CL[q[2]]));
      const Q = V.plot({ x: 430, y: 40, w: 180, h: 200, xr: [0, 12], yr: [0.5, 1] }).axes({ xl: "round", yl: "test accuracy", xt: [0, 4, 8, 12], yt: [0.5, 0.75, 1], grid: false });
      V.text(430, 24, "accuracy per round", "ink", { bold: true, size: 11 });
      V.polyline(S.rounds.slice(0, this.rd(k) + 1).map((v, i) => [Q.X(i), Q.Y(v.acc)]), "purple", 2.5);
      V.dot(430, 290, 6, "blue"); V.text(442, 290, "true label (6 of them)", "ink", { size: 11 });
      V.circle(430, 312, 4.2, "blue", { ring: true, w: 1.6 }); V.text(442, 312, "pseudo-label", "ink", { size: 11 });
      V.dot(430, 334, 2.6, "faint"); V.text(442, 334, "unlabelled", "ink", { size: 11 });
    },
  });

  // ======================================================== SEMI-SUPERVISED 2. Label propagation
  R({
    id: "ml-label-propagation", svg: true, group: "Machine Learning", title: "Label propagation: labels flow along a graph of neighbours",
    link: ML + "10_Semi_Self_Supervised_Learning/02_Label_Propagation/", steps: 50, rate: 5, seed: 6,
    params: [{ id: "kn", label: "neighbours per point", min: 3, max: 15, step: 1, value: 10 }],
    phases: [
      { name: "Build a similarity graph", text: "Connect every point to its nearest neighbours. The idea: points joined by short edges probably share a label. Only 6 points are labelled (big dots), all at the outer tips of the moons." },
      { name: "Spread the labels", text: "Each step, every point takes the weighted average of its neighbours' label scores, while the 6 known points keep their labels. Colour strength = how sure the point is." },
      { name: "Converged", text: "The scores settle and each point takes the class with the higher score. Labels follow the <b>shape</b> of the data (the moons), not straight lines: compare with simply copying the nearest of the 6 labels. The number of neighbours matters: with 3, the graph falls apart and some points are never reached; more neighbours connect each moon well but also add shortcut edges between the moons (red)." },
    ],
    phase: byK([0, 6, 40]),
    init(S, r) {
      S.pts = moons(r, 200, 0.045); const n = S.pts.length, K = S.params.kn;
      const tip = (c) => S.pts.map((p, j) => j).filter((j) => S.pts[j][2] === c).sort((a, b) => (c ? S.pts[b][0] - S.pts[a][0] : S.pts[a][0] - S.pts[b][0])).slice(0, 3), lab = [...tip(0), ...tip(1)];
      S.lab = lab;
      const nb = S.pts.map((p, i) => S.pts.map((q, j) => [ml.d2([p[0], p[1]], [q[0], q[1]]), j]).filter((v) => v[1] !== i).sort((a, b) => a[0] - b[0]).slice(0, K));
      const W = S.pts.map(() => new Map()), sig2 = ml.mean(nb.map((l) => l[K - 1][0]));
      nb.forEach((l, i) => l.forEach(([d, j]) => { const w = Math.exp(-d / sig2); W[i].set(j, w); W[j].set(i, w); }));
      S.edges = []; W.forEach((m, i) => m.forEach((w, j) => { if (i < j) S.edges.push([i, j]); }));
      let F = S.pts.map((_, i) => (lab.includes(i) ? (S.pts[i][2] ? [0, 1] : [1, 0]) : [0, 0]));
      S.hist = [F];
      for (let t = 1; t < 50 * 4; t++) {
        const prev = F; F = F.map((f, i) => { if (lab.includes(i)) return f; let a = 0, b = 0, s = 0; W[i].forEach((w, j) => { a += w * prev[j][0]; b += w * prev[j][1]; s += w; }); return [a / s, b / s]; });
        if (t % 4 === 0) S.hist.push(F);
      }
      S.nn = ml.mean(S.pts.map((p) => +(nn1(lab.map((i) => S.pts[i]), p)[2] === p[2])));
      S.acc = S.hist.map((F2) => ml.mean(S.pts.map((p, i) => (F2[i][0] + F2[i][1] < 1e-9 ? 0 : +((F2[i][1] > F2[i][0] ? 1 : 0) === p[2])))));
      S.cross = S.edges.filter(([i, j]) => S.pts[i][2] !== S.pts[j][2]).length;
    },
    readouts(S, k) { const F = S.hist[k]; return [["step", k * 4], ["points reached", F.filter((f) => f[0] + f[1] > 1e-6).length + " of 200"], ["share of all 200 points labelled correctly", pct(S.acc[k])], ["same, nearest of the 6 labels only", pct(S.nn)], ["edges joining the two moons", S.cross + " of " + S.edges.length]]; },
    draw(V, S, k) {
      const F = S.hist[k], P = V.plot({ x: 40, y: 14, w: 330, h: 320 }).axes({ grid: false });
      S.edges.forEach(([i, j]) => { const a = S.pts[i], b = S.pts[j], cross = a[2] !== b[2]; V.line(P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), cross ? "red" : "grid", cross ? 1.4 : 0.8, { opacity: cross ? 0.9 : 0.8 }); });
      S.pts.forEach((p, i) => { const f = F[i], s = f[0] + f[1]; if (s < 1e-9) { V.dot(P.X(p[0]), P.Y(p[1]), 3, "faint", { opacity: 0.5 }); return; } const c = f[1] > f[0] ? 1 : 0, conf = Math.abs(f[1] - f[0]) / s; V.dot(P.X(p[0]), P.Y(p[1]), 3.6, CL[c], { opacity: 0.25 + 0.75 * Math.min(1, conf * 4 + (k >= 40 ? 1 : 0)) }); });
      S.lab.forEach((i) => V.dot(P.X(S.pts[i][0]), P.Y(S.pts[i][1]), 7, CL[S.pts[i][2]]));
      const Q = V.plot({ x: 430, y: 40, w: 180, h: 200, xr: [0, 49], yr: [0, 1] }).axes({ xl: "step (× 4)", yl: "accuracy", xt: [0, 25, 49], yt: [0, 0.5, 1], grid: false });
      V.text(430, 24, "share labelled correctly", "ink", { bold: true, size: 11 });
      V.polyline(S.acc.slice(0, k + 1).map((v, i) => [Q.X(i), Q.Y(v)]), "purple", 2.5);
      V.line(430, 300, 450, 300, "red", 1.4); V.text(456, 302, "edge between the moons", "ink", { size: 11 });
      V.dot(440, 324, 7, "blue"); V.text(456, 326, "known label", "ink", { size: 11 });
    },
  });

  // ======================================================== SELF-SUPERVISED 3. Contrastive learning
  const VIEWS = 8;
  function infoNCE(th, tau) {
    const n = th.length, z = th.map((t) => [Math.cos(t), Math.sin(t)]); let L = 0;
    for (let i = 0; i < n; i++) { const pos = i ^ 1; let den = 0; for (let j = 0; j < n; j++) if (j !== i) den += Math.exp((z[i][0] * z[j][0] + z[i][1] * z[j][1]) / tau); L += -((z[i][0] * z[pos][0] + z[i][1] * z[pos][1]) / tau - Math.log(den)); }
    return L / n;
  }
  R({
    id: "ml-contrastive", svg: true, group: "Machine Learning", title: "Contrastive learning: pull two views of the same image together, push the rest apart",
    link: ML + "10_Semi_Self_Supervised_Learning/03_Contrastive_Learning/", steps: 60, rate: 6, seed: 4,
    params: [{ id: "tau", label: "temperature τ", min: 0.1, max: 1, step: 0.05, value: 0.3, fmt: (v) => v.toFixed(2) }],
    phases: [
      { name: "Two views of each image", text: "Each of 8 images is augmented twice (cropped, recoloured). Both <b>views</b> go through the encoder and land on the unit circle as embeddings. Same colour = same image. At first they are scattered at random." },
      { name: "InfoNCE loss", text: "For each view, the loss asks: among all other views in the batch, can you pick out your partner? It is a softmax over similarities divided by the <b>temperature τ</b>. Gradient descent moves partners together (<b>alignment</b>) and different images apart (<b>uniformity</b>)." },
      { name: "A useful embedding", text: "Pairs end up together and the 8 images spread evenly around the circle. No labels were used: the task itself supplied the supervision. (Simplified: here each embedding moves directly; a real encoder is a neural network shared by all images.)" },
    ],
    phase: byK([0, 6, 40]),
    init(S, r) {
      let th = Array.from({ length: VIEWS * 2 }, () => r() * 2 * Math.PI); const tau = S.params.tau; S.hist = [th.slice()]; S.loss = [infoNCE(th, tau)];
      for (let t = 0; t < 59; t++) {
        const g = th.map((_, i) => { const a = th.slice(), b = th.slice(); a[i] += 1e-4; b[i] -= 1e-4; return (infoNCE(a, tau) - infoNCE(b, tau)) / 2e-4; });
        th = th.map((v, i) => v - 0.35 * tau * th.length * g[i] / 4); S.hist.push(th.slice()); S.loss.push(infoNCE(th, tau));
      }
      S.stats = S.hist.map((h) => { let ps = 0, ns = 0, nn = 0; for (let i = 0; i < h.length; i++) for (let j = i + 1; j < h.length; j++) { const c = Math.cos(h[i] - h[j]); if (j === (i ^ 1)) ps += c; else { ns += c; nn++; } } return { pos: ps / VIEWS, neg: ns / nn }; });
    },
    readouts(S, k) { const st = S.stats[k]; return [["step", k], ["InfoNCE loss", S.loss[k].toFixed(3)], ["avg similarity of partners", st.pos.toFixed(3)], ["avg similarity of non-partners", st.neg.toFixed(3)]]; },
    draw(V, S, k, f) {
      const th = S.hist[Math.min(59, k)], cx = 180, cy = 176, rad = 130, pal = ["blue", "orange", "purple", "green", "red", "ink", "faint", "blue"];
      V.circle(cx, cy, rad, "grid", { ring: true, w: 1.2 });
      if (k >= 6) for (let i = 0; i < VIEWS; i++) { const a = th[2 * i], b = th[2 * i + 1]; V.line(cx + rad * Math.cos(a), cy - rad * Math.sin(a), cx + rad * Math.cos(b), cy - rad * Math.sin(b), pal[i], 1.2, { opacity: 0.5, "stroke-dasharray": "3 3" }); }
      th.forEach((t, i) => { const c = pal[i >> 1], x = cx + rad * Math.cos(t), y = cy - rad * Math.sin(t); if ((i >> 1) === 7) V.circle(x, y, 6, c, { ring: true, w: 2.5 }); else V.dot(x, y, 6, c); V.text(x + 10 * Math.cos(t), y - 10 * Math.sin(t) + 3, String((i >> 1) + 1), "faint", { size: 9, anchor: "middle" }); });
      V.text(cx, 20, "embeddings on the unit circle", "ink", { bold: true, size: 12, anchor: "middle" });
      const lo = Math.min(...S.loss), hi = Math.max(...S.loss), Q = V.plot({ x: 400, y: 40, w: 210, h: 170, xr: [0, 59], yr: [lo - 0.05 * (hi - lo + 1e-9), hi + 0.05 * (hi - lo + 1e-9)] }).axes({ xl: "step", yl: "InfoNCE loss", xt: [0, 30, 59], grid: false });
      V.text(400, 24, "loss", "ink", { bold: true, size: 11 });
      V.polyline(S.loss.slice(0, k + 1).map((v, i) => [Q.X(i), Q.Y(v)]), "purple", 2.5);
      const st = S.stats[k];
      V.text(400, 262, "partners (alignment)", "faint", { size: 11 }); V.meter(400, 272, 140, (st.pos + 1) / 2, "green", st.pos.toFixed(2));
      V.text(400, 304, "non-partners (want low)", "faint", { size: 11 }); V.meter(400, 314, 140, (st.neg + 1) / 2, "red", st.neg.toFixed(2));
    },
  });

  // ======================================================== SELF-SUPERVISED 4. Masked modelling
  const T = 32;
  R({
    id: "ml-masked-modelling", svg: true, group: "Machine Learning", title: "Masked modelling: hide part of the input and learn to fill it in",
    link: ML + "10_Semi_Self_Supervised_Learning/04_Masked_Modelling_BYOL_DINO/", steps: 48, rate: 4, seed: 15,
    params: [{ id: "mask", label: "share of the signal hidden", min: 0.1, max: 0.8, step: 0.05, value: 0.4, fmt: (v) => pct(v) }, { id: "block", label: "hide one contiguous block", min: 0, max: 1, value: 1, fmt: (v) => (v ? "yes" : "no (random points)") }],
    phases: [
      { name: "Unlabelled signals", text: "300 sensor signals with <b>no labels</b>. Each is a wave plus a trend, with noise. Self-supervised learning invents a task from the data itself." },
      { name: "The pretext task: hide and predict", text: "Hide part of a new signal (grey band) and ask the model to fill it in from the visible part. To do this well, the model must learn what signals in this domain look like: their typical shapes." },
      { name: "Filled in from learned structure", text: "Here the model is a set of 6 basic shapes (principal components) learned from the 300 signals; it fits them to the visible points and reads off the hidden ones (purple). Compare with filling in the average signal (dashed). Large masks make the task harder." },
    ],
    phase: byK([0, 10, 24]),
    init(S, r) {
      const gen = () => { const a = 0.6 + 0.6 * r(), f = r() < 0.5 ? 1 : 2, ph = r() * 2 * Math.PI, b = r.normal() * 0.4; return Array.from({ length: T }, (_, t) => a * Math.sin(2 * Math.PI * f * t / T + ph) + b * (t / T - 0.5) + r.normal() * 0.08); };
      const train = Array.from({ length: 300 }, gen), mu = Array.from({ length: T }, (_, t) => ml.mean(train.map((s) => s[t])));
      const Xc = train.map((s) => s.map((v, t) => v - mu[t])), C = Array.from({ length: T }, (_, i) => Array.from({ length: T }, (_, j) => ml.mean(Xc.map((s) => s[i] * s[j]))));
      const comps = []; let M = C.map((row) => row.slice());
      for (let c = 0; c < 6; c++) { let v = Array.from({ length: T }, () => r() - 0.5); for (let it = 0; it < 80; it++) { const w = M.map((row) => ml.dot(row, v)), nrm = Math.sqrt(ml.dot(w, w)); v = w.map((x) => x / nrm); } const lam = ml.dot(v, M.map((row) => ml.dot(row, v))); comps.push(v); M = M.map((row, i) => row.map((x, j) => x - lam * v[i] * v[j])); }
      S.mu = mu; S.comps = comps;
      const tests = Array.from({ length: 50 }, gen), nh = Math.round(S.params.mask * T);
      const maskOf = () => { if (S.params.block) { const s0 = 2 + Math.floor(r() * (T - nh - 3)); return Array.from({ length: T }, (_, t) => t >= s0 && t < s0 + nh); } const idx = ml.shuffle(r, [...Array(T).keys()]).slice(0, nh); return Array.from({ length: T }, (_, t) => idx.includes(t)); };
      const fill = (s, m) => { const vis = [...Array(T).keys()].filter((t) => !m[t]); const A = vis.map((t) => comps.map((c) => c[t])), y = vis.map((t) => s[t] - mu[t]); const w = ml.lstsq(A, y, 1e-3); return Array.from({ length: T }, (_, t) => mu[t] + ml.dot(w, comps.map((c) => c[t]))); };
      S.cases = tests.map((s) => { const m = maskOf(), rec = fill(s, m), hid = [...Array(T).keys()].filter((t) => m[t]); return { s, m, rec, e: Math.sqrt(ml.mean(hid.map((t) => (rec[t] - s[t]) ** 2))), eMean: Math.sqrt(ml.mean(hid.map((t) => (mu[t] - s[t]) ** 2))) }; });
      S.err = ml.mean(S.cases.map((c) => c.e)); S.errMean = ml.mean(S.cases.map((c) => c.eMean)); S.train = train.slice(0, 12);
    },
    readouts(S) { return [["hidden points per signal", Math.round(S.params.mask * T) + " of " + T], ["fill-in error (RMSE), learned shapes", S.err.toFixed(3)], ["fill-in error, average signal", S.errMean.toFixed(3)], ["averaged over", "50 new signals"]]; },
    draw(V, S, k) {
      if (k < 10) {
        const P = V.plot({ x: 50, y: 30, w: 540, h: 255, xr: [0, T - 1], yr: [-2, 2] }).axes({ xl: "time", yl: "signal", xt: [], yt: [-2, 0, 2] });
        V.text(320, 16, "some of the 300 unlabelled training signals", "ink", { bold: true, size: 12, anchor: "middle" });
        S.train.forEach((s, i) => V.polyline(s.map((v, t) => [P.X(t), P.cy(v)]), CL[i % 4], 1.4, { opacity: 0.7 }));
        return;
      }
      const c = S.cases[Math.min(S.cases.length - 1, Math.floor((k - 10) / 2))];
      const P = V.plot({ x: 50, y: 30, w: 540, h: 255, xr: [0, T - 1], yr: [-2, 2] }).axes({ xl: "time", yl: "signal", xt: [], yt: [-2, 0, 2] });
      c.m.forEach((h, t) => { if (h) V.rect(P.X(t - 0.5), P.y, P.X(1) - P.X(0), P.h, "grid", { rx: 0, opacity: 0.9 }); });
      V.text(320, 16, "new signal: grey = hidden from the model", "ink", { bold: true, size: 12, anchor: "middle" });
      c.s.forEach((v, t) => { if (c.m[t]) V.circle(P.X(t), P.cy(v), 4, "ink", { ring: true, w: 1.2 }); else V.dot(P.X(t), P.cy(v), 4, "blue"); });
      if (k >= 24) { V.polyline(S.mu.map((v, t) => [P.X(t), P.cy(v)]), "faint", 1.5, { "stroke-dasharray": "5 4" }); V.polyline(c.rec.map((v, t) => [P.X(t), P.cy(v)]), "purple", 2.5); }
      V.dot(60, 336, 4, "blue"); V.text(70, 338, "visible", "ink", { size: 11 }); V.circle(140, 336, 4, "ink", { ring: true, w: 1.2 }); V.text(150, 338, "hidden (true value)", "ink", { size: 11 });
      if (k >= 24) { V.line(280, 336, 300, 336, "purple", 2.5); V.text(306, 338, "model's fill-in", "ink", { size: 11 }); V.line(420, 336, 440, 336, "faint", 1.5, { "stroke-dasharray": "5 4" }); V.text(446, 338, "average signal", "ink", { size: 11 }); }
    },
  });

  // ======================================================== RL shared: grid world
  const GR = 5, GC = 6, WALLS = ["1,1", "1,2", "3,3", "3,4"], GOAL = "0,5", PIT = "2,5", START = [4, 0];
  const ACTS = [[-1, 0], [0, 1], [1, 0], [0, -1]], ANAME = ["up", "right", "down", "left"], ARROW = ["↑", "→", "↓", "←"];
  const isWall = (r, c) => r < 0 || c < 0 || r >= GR || c >= GC || WALLS.includes(r + "," + c);
  const term = (s) => s[0] + "," + s[1] === GOAL || s[0] + "," + s[1] === PIT;
  const moveTo = (s, a) => { const n = [s[0] + ACTS[a][0], s[1] + ACTS[a][1]]; return isWall(n[0], n[1]) ? s : n; };
  const reward = (s, step) => (s[0] + "," + s[1] === GOAL ? 1 : s[0] + "," + s[1] === PIT ? -1 : step);
  const outcomes = (s, a, slip) => [[a, 1 - slip], [(a + 1) % 4, slip / 2], [(a + 3) % 4, slip / 2]].filter((o) => o[1] > 0).map(([b, p]) => [moveTo(s, b), p]);
  function valueIteration(gamma, slip, step, sweeps) {
    let Vv = Array.from({ length: GR }, () => new Array(GC).fill(0)); const hist = [Vv.map((r) => r.slice())], deltas = [0];
    for (let it = 0; it < sweeps; it++) {
      const N = Vv.map((r) => r.slice()); let d = 0;
      for (let r = 0; r < GR; r++) for (let c = 0; c < GC; c++) { if (isWall(r, c)) continue; const s = [r, c]; if (term(s)) { N[r][c] = 0; continue; } N[r][c] = Math.max(...ACTS.map((_, a) => sum(outcomes(s, a, slip).map(([n, p]) => p * (reward(n, step) + (term(n) ? 0 : gamma * Vv[n[0]][n[1]])))))); d = Math.max(d, Math.abs(N[r][c] - Vv[r][c])); }
      Vv = N; hist.push(Vv.map((r) => r.slice())); deltas.push(d);
    }
    const pol = (Vt) => Vt.map((row, r) => row.map((_, c) => { const s = [r, c]; if (isWall(r, c) || term(s)) return -1; return ml.argmax(ACTS.map((_, a) => sum(outcomes(s, a, slip).map(([n, p]) => p * (reward(n, step) + (term(n) ? 0 : gamma * Vt[n[0]][n[1]])))))); }));
    return { hist, deltas, pol };
  }
  function drawGrid(V, x0, y0, cs, cell) {
    for (let r = 0; r < GR; r++) for (let c = 0; c < GC; c++) {
      const x = x0 + c * cs, y = y0 + r * cs, key = r + "," + c;
      if (WALLS.includes(key)) { V.rect(x, y, cs - 2, cs - 2, "ink", { rx: 3, opacity: 0.75 }); continue; }
      if (key === GOAL) { V.rect(x, y, cs - 2, cs - 2, "green", { rx: 3, opacity: 0.35 }); V.text(x + cs / 2, y + cs / 2 + 4, "+1", "green", { bold: true, size: 13, anchor: "middle" }); continue; }
      if (key === PIT) { V.rect(x, y, cs - 2, cs - 2, "red", { rx: 3, opacity: 0.3 }); V.text(x + cs / 2, y + cs / 2 + 4, "−1", "red", { bold: true, size: 13, anchor: "middle" }); continue; }
      V.rect(x, y, cs - 2, cs - 2, "grid", { rx: 3 });
      if (cell) cell(r, c, x, y);
    }
  }

  // ======================================================== RL 1. Agent-environment loop
  R({
    id: "ml-rl-loop", svg: true, group: "Machine Learning", title: "Reinforcement learning: the agent-environment loop",
    link: ML + "11_Reinforcement_Learning/01_Agent_Environment_Loop/", steps: 60, rate: 3, seed: 21,
    params: [{ id: "pol", label: "policy", min: 0, max: 1, value: 1, fmt: (v) => (v ? "good (planned)" : "random") }, { id: "gamma", label: "discount γ", min: 0.5, max: 1, step: 0.01, value: 0.9, fmt: (v) => v.toFixed(2) }],
    phases: [
      { name: "State", text: "The <b>environment</b> is a small grid. The <b>agent</b> (purple) sees its <b>state</b>: which square it is on. Walls are dark; the green square pays +1 and ends the episode, the red one pays −1. Every move costs −0.04." },
      { name: "Action, reward, next state", text: "The agent picks an <b>action</b> (up, right, down, left) using its <b>policy</b>. The environment answers with a <b>reward</b> and the next state. 20% of the time the floor is slippery and the agent slides sideways." },
      { name: "Return", text: "The agent's goal is the <b>return</b>: the sum of rewards, with each future reward discounted by γ per step. A random policy wanders and often falls into the pit; a good policy heads for +1. Lower γ to make the agent care less about distant rewards." },
    ],
    phase: byK([0, 4, 20]),
    init(S, r) {
      const vi = valueIteration(0.95, 0.2, -0.04, 60), pol = vi.pol(vi.hist[60]);
      let s = START.slice(); S.traj = [{ s: s.slice() }];
      for (let t = 0; t < 59 && !term(s); t++) {
        const a = S.params.pol ? pol[s[0]][s[1]] : Math.floor(r() * 4), u = r(), b = u < 0.8 ? a : u < 0.9 ? (a + 1) % 4 : (a + 3) % 4, n = moveTo(s, b), rw = reward(n, -0.04);
        S.traj[S.traj.length - 1].a = a; S.traj[S.traj.length - 1].slip = b !== a; S.traj[S.traj.length - 1].r = rw; s = n; S.traj.push({ s: s.slice() });
      }
      S.G = (upto) => sum(S.traj.slice(0, upto).map((st, i) => (st.r || 0) * S.params.gamma ** i));
    },
    readouts(S, k) { const t = Math.min(k, S.traj.length - 1), st = S.traj[t], prev = t ? S.traj[t - 1] : null; return [["time step t", t], ["state (row, col)", `(${st.s[0]}, ${st.s[1]})`], ["last action", prev ? ANAME[prev.a] + (prev.slip ? " (slipped)" : "") : "-"], ["last reward", prev ? prev.r.toFixed(2) : "-"], ["discounted return so far", S.G(t).toFixed(3)]]; },
    draw(V, S, k, f) {
      const t = Math.min(k, S.traj.length - 1), cs = 54, x0 = 20, y0 = 30;
      drawGrid(V, x0, y0, cs);
      V.polyline(S.traj.slice(0, t + 1).map((st) => [x0 + st.s[1] * cs + cs / 2 - 1, y0 + st.s[0] * cs + cs / 2 - 1]), "purple", 2, { opacity: 0.45 });
      const cur = S.traj[t].s, nxt = S.traj[Math.min(t + 1, S.traj.length - 1)].s, e = k < S.traj.length - 1 ? ease(f) : 0;
      V.dot(x0 + lerp(cur[1], nxt[1], e) * cs + cs / 2 - 1, y0 + lerp(cur[0], nxt[0], e) * cs + cs / 2 - 1, 11, "purple");
      V.text(x0 + START[1] * cs + 6, y0 + START[0] * cs + 12, "start", "faint", { size: 9 });
      const ax = 380, sub = Math.floor(f * 3);
      V.box(ax + 40, 40, 160, 46, "purple", { w: 2 }); V.text(ax + 120, 63, "agent (policy)", "purple", { bold: true, anchor: "middle", size: 12 });
      V.box(ax + 40, 200, 160, 46, "blue", { w: 2 }); V.text(ax + 120, 223, "environment", "blue", { bold: true, anchor: "middle", size: 12 });
      V.arrow(ax + 200, 63, ax + 200, 200, sub === 0 ? "purple" : "faint", sub === 0 ? 2.5 : 1.5); V.text(ax + 208, 140, "action", sub === 0 ? "purple" : "faint", { size: 11 });
      V.arrow(ax + 40, 223, ax + 40, 86, sub >= 1 ? "blue" : "faint", sub >= 1 ? 2.5 : 1.5); V.text(ax + 32, 140, "state, reward", sub >= 1 ? "blue" : "faint", { size: 11, anchor: "end" });
      const prev = t ? S.traj[t - 1] : null;
      if (prev) { V.text(ax + 120, 282, `a = ${ANAME[prev.a]}${prev.slip ? " (slipped)" : ""}`, "ink", { size: 11, anchor: "middle" }); V.text(ax + 120, 302, `r = ${prev.r.toFixed(2)}   G = ${S.G(t).toFixed(3)}`, "ink", { size: 12, anchor: "middle", mono: true }); }
      if (term(cur)) V.label(ax + 120, 330, "episode over", "green", { size: 11 });
    },
  });

  // ======================================================== RL 2. Value iteration
  R({
    id: "ml-value-iteration", svg: true, group: "Machine Learning", title: "Value iteration: plan by repeatedly looking one step ahead",
    link: ML + "11_Reinforcement_Learning/02_Value_Iteration/", steps: 40, rate: 3, seed: 1,
    params: [{ id: "gamma", label: "discount γ", min: 0.5, max: 0.99, step: 0.01, value: 0.95, fmt: (v) => v.toFixed(2) }, { id: "slip", label: "chance of slipping sideways", min: 0, max: 0.6, step: 0.05, value: 0.2, fmt: (v) => pct(v) }, { id: "step", label: "reward per move", min: -0.5, max: 0, step: 0.02, value: -0.04, fmt: (v) => v.toFixed(2) }],
    phases: [
      { name: "All values start at 0", text: "When the agent <b>knows the rules</b> (where each action can lead, with what probability, and the rewards), it can plan without acting. The <b>value</b> V(s) of a square is the best expected return starting from it." },
      { name: "Sweep: one step of look-ahead", text: "Each sweep updates every square with the <b>Bellman equation</b>: try each action, average over where you might slip to, take reward + γ × value of the landing square, and keep the best action. Good values spread backwards from +1." },
      { name: "Converged: read off the policy", text: "When values stop changing, the arrows (best action in each square) form the optimal policy. Raise the slip chance: the agent takes a longer route away from the pit. Make moves very costly: it rushes, even past the pit." },
    ],
    phase: byK([0, 3, 25]),
    init(S) { S.vi = valueIteration(S.params.gamma, S.params.slip, S.params.step, 39); },
    readouts(S, k) { const Vt = S.vi.hist[k]; return [["sweep", k], ["biggest change this sweep", S.vi.deltas[k].toFixed(4)], ["V(start)", Vt[START[0]][START[1]].toFixed(3)], ["V(square left of +1)", Vt[0][4].toFixed(3)]]; },
    draw(V, S, k) {
      const Vt = S.vi.hist[k], pol = S.vi.pol(Vt), cs = 62, x0 = 20, y0 = 26, vmax = 1;
      drawGrid(V, x0, y0, cs, (r, c, x, y) => {
        const v = Vt[r][c]; V.rect(x, y, cs - 2, cs - 2, v >= 0 ? "green" : "red", { rx: 3, opacity: Math.min(0.55, Math.abs(v) / vmax * 0.55) });
        V.text(x + cs / 2, y + 18, v.toFixed(2), "ink", { size: 11, anchor: "middle", mono: true });
        if (k >= 1 && pol[r][c] >= 0) V.text(x + cs / 2, y + 44, ARROW[pol[r][c]], "purple", { size: 20, anchor: "middle", bold: true });
      });
      V.text(x0 + 4, y0 + START[0] * cs + cs - 6, "start", "faint", { size: 9 });
      const Q = V.plot({ x: 430, y: 40, w: 180, h: 170, xr: [0, 39], yr: [0, Math.max(0.05, ...S.vi.deltas)] }).axes({ xl: "sweep", yl: "biggest change", xt: [0, 20, 39], grid: false });
      V.text(430, 24, "convergence", "ink", { bold: true, size: 11 });
      V.polyline(S.vi.deltas.slice(1, k + 1).map((d, i) => [Q.X(i + 1), Q.Y(d)]), "purple", 2);
      V.text(430, 260, "V(s) = max over actions of", "faint", { size: 11 }); V.text(430, 280, "Σ p(s′) [ r + γ V(s′) ]", "ink", { size: 13, mono: true });
    },
  });

  // ======================================================== RL 3. Q-learning (and SARSA) on a cliff
  const CR = 4, CC = 10;
  function cliffRun(r, algo, eps, alpha, episodes) {
    const Q = Array.from({ length: CR * CC }, () => [0, 0, 0, 0]), snaps = [], rets = [];
    const step = (s, a) => { const rr = Math.floor(s / CC), cc = s % CC, n = [clamp(rr + ACTS[a][0], 0, CR - 1), clamp(cc + ACTS[a][1], 0, CC - 1)]; if (n[0] === CR - 1 && n[1] > 0 && n[1] < CC - 1) return [(CR - 1) * CC, -100, false]; const ns = n[0] * CC + n[1]; return [ns, -1, ns === CR * CC - 1]; };
    const pick = (s) => (r() < eps ? Math.floor(r() * 4) : ml.argmax(Q[s]));
    for (let ep = 0; ep < episodes; ep++) {
      let s = (CR - 1) * CC, a = pick(s), G = 0;
      for (let t = 0; t < 200; t++) {
        const [ns, rw, done] = step(s, a); G += rw; const na = pick(ns);
        const target = done ? rw : rw + (algo === "q" ? Math.max(...Q[ns]) : Q[ns][na]);
        Q[s][a] += alpha * (target - Q[s][a]); s = ns; a = na; if (done) break;
      }
      rets.push(G); if (ep % 5 === 4) snaps.push(Q.map((q) => q.slice()));
    }
    return { snaps, rets };
  }
  const greedyPath = (Q) => { let s = (CR - 1) * CC; const path = [s]; for (let t = 0; t < 40 && s !== CR * CC - 1; t++) { const a = ml.argmax(Q[s]), rr = Math.floor(s / CC), cc = s % CC, n = [clamp(rr + ACTS[a][0], 0, CR - 1), clamp(cc + ACTS[a][1], 0, CC - 1)]; if (n[0] === CR - 1 && n[1] > 0 && n[1] < CC - 1) { path.push(-1); break; } s = n[0] * CC + n[1]; if (path.includes(s)) break; path.push(s); } return path; };
  R({
    id: "ml-q-learning", svg: true, group: "Machine Learning", title: "Q-learning (and SARSA): learning action values by trial and error",
    link: ML + "11_Reinforcement_Learning/03_Q_Learning/", steps: 60, rate: 5, seed: 3,
    params: [{ id: "eps", label: "exploration ε", min: 0, max: 0.4, step: 0.02, value: 0.1, fmt: (v) => v.toFixed(2) }, { id: "alpha", label: "learning rate α", min: 0.05, max: 1, step: 0.05, value: 0.5, fmt: (v) => v.toFixed(2) }],
    phases: [
      { name: "No map, only experience", text: "Now the agent does <b>not</b> know the rules. It must walk from S to G along a cliff (red): stepping on it costs −100 and sends it back to S. Every step costs −1. It keeps a table <b>Q(s, a)</b>: the expected return for taking action a in square s." },
      { name: "Learn from each step", text: "After every move, Q-learning nudges Q(s, a) towards <b>r + max Q(s′, ·)</b>: the reward plus the best value it believes it can get next. With probability ε it explores a random action. Arrows show the current best action in each square." },
      { name: "Q-learning vs SARSA", text: "Q-learning learns the <b>shortest</b> path, right along the cliff edge (purple). But while it still explores, random steps sometimes drop it off, so its reward per episode during training (blue) is <b>lower</b> than that of SARSA (orange), which learns from the actions it actually takes and so prefers a safer route. Set ε to 0 and both stop falling." },
    ],
    phase: byK([0, 6, 40]),
    init(S, r) {
      S.q = cliffRun(r, "q", S.params.eps, S.params.alpha, 300); S.sa = cliffRun(r, "sarsa", S.params.eps, S.params.alpha, 300);
      const sm = (a) => a.map((_, i) => ml.mean(a.slice(Math.max(0, i - 19), i + 1)));
      S.qs = sm(S.q.rets); S.ss = sm(S.sa.rets);
    },
    readouts(S, k) { const ep = (k + 1) * 5, Q = S.q.snaps[k], pq = greedyPath(Q), ps = greedyPath(S.sa.snaps[k]); const len = (p) => (p.includes(-1) || p[p.length - 1] !== CR * CC - 1 ? "not yet" : p.length - 1 + " steps"); return [["episodes", ep], ["Q-learning greedy path", len(pq)], ["SARSA greedy path", len(ps)], ["avg reward, last 20 episodes: Q / SARSA", `${S.qs[ep - 1].toFixed(1)} / ${S.ss[ep - 1].toFixed(1)}`]]; },
    draw(V, S, k) {
      const Q = S.q.snaps[k], cs = 44, x0 = 50, y0 = 24;
      for (let rr = 0; rr < CR; rr++) for (let cc = 0; cc < CC; cc++) {
        const x = x0 + cc * cs, y = y0 + rr * cs, s = rr * CC + cc, cliff = rr === CR - 1 && cc > 0 && cc < CC - 1;
        if (cliff) { V.rect(x, y, cs - 2, cs - 2, "red", { rx: 3, opacity: 0.35 }); continue; }
        const mx = Math.max(...Q[s]); V.rect(x, y, cs - 2, cs - 2, "blue", { rx: 3, opacity: 0.06 + 0.4 * clamp(1 + mx / 25, 0, 1) });
        if (s === CR * CC - 1) { V.text(x + cs / 2, y + cs / 2 + 5, "G", "green", { bold: true, size: 16, anchor: "middle" }); continue; }
        if (k >= 6 && Q[s].some((v) => v !== 0)) V.text(x + cs / 2, y + cs / 2 + 6, ARROW[ml.argmax(Q[s])], "ink", { size: 16, anchor: "middle", opacity: 0.7 });
        if (s === (CR - 1) * CC) V.text(x + 6, y + 12, "S", "ink", { bold: true, size: 11 });
      }
      V.text(x0 + CC * cs / 2, y0 + (CR - 1) * cs + cs / 2 + 4, "the cliff (−100)", "red", { size: 11, anchor: "middle", bold: true });
      if (k >= 6) { [[greedyPath(Q), "purple", 0], [greedyPath(S.sa.snaps[k]), "orange", 1]].forEach(([p, col, o]) => { const pts = p.filter((s) => s >= 0).map((s) => [x0 + (s % CC) * cs + cs / 2 - 1 + (o ? 4 : -4), y0 + Math.floor(s / CC) * cs + cs / 2 - 1 + (o ? 4 : -4)]); if (k >= 40 || o === 0) V.polyline(pts, col, 3, { opacity: 0.85 }); }); }
      const ep = (k + 1) * 5, P = V.plot({ x: 80, y: 222, w: 520, h: 100, xr: [0, 300], yr: [-100, 0] }).axes({ xl: "episode", yl: "reward per episode", xt: [0, 100, 200, 300], yt: [-100, -50, 0], grid: false });
      V.polyline(S.qs.slice(0, ep).map((v, i) => [P.X(i + 1), P.cy(v)]), "blue", 2); if (k >= 40) V.polyline(S.ss.slice(0, ep).map((v, i) => [P.X(i + 1), P.cy(v)]), "orange", 2);
      V.text(P.x + P.w - 4, P.y + 10, "Q-learning", "blue", { size: 10, anchor: "end", bold: true }); if (k >= 40) V.text(P.x + P.w - 4, P.y + 24, "SARSA", "orange", { size: 10, anchor: "end", bold: true });
    },
  });

  // ======================================================== RL 4. Deep Q-network (linear function approximation, replay, target net)
  const RBF = 12, rbf = (x) => Array.from({ length: RBF }, (_, i) => Math.exp(-((x - i / (RBF - 1)) ** 2) / (2 * 0.06 * 0.06)));
  function dqnRun(r, useTarget, useReplay, episodes) {
    let W = [new Array(RBF).fill(0), new Array(RBF).fill(0)], Wt = W.map((w) => w.slice()); const buf = [], snaps = [], rets = [], losses = []; let steps = 0;
    const q = (w, x) => [ml.dot(w[0], rbf(x)), ml.dot(w[1], rbf(x))];
    for (let ep = 0; ep < episodes; ep++) {
      let x = 0.15 + 0.15 * r(), G = 0, disc = 1, eps = Math.max(0.05, 1 - ep / (episodes * 0.6)), L = [];
      for (let t = 0; t < 60; t++) {
        const a = r() < eps ? (r() < 0.5 ? 0 : 1) : ml.argmax(q(W, x)), nx = x + (a ? 0.06 : -0.06) + r.normal() * 0.01;
        let rw = -0.01, done = false; if (nx >= 1) { rw = 1; done = true; } else if (nx <= 0) { rw = 0.3; done = true; }
        buf.push([x, a, rw, clamp(nx, 0, 1), done]); if (buf.length > 2000) buf.shift(); G += disc * rw; disc *= 0.95;
        const batch = useReplay ? Array.from({ length: 16 }, () => buf[Math.floor(r() * buf.length)]) : [buf[buf.length - 1]];
        batch.forEach(([bx, ba, br, bnx, bd]) => { const f = rbf(bx), tgt = br + (bd ? 0 : 0.95 * Math.max(...q(useTarget ? Wt : W, bnx))), err = tgt - ml.dot(W[ba], f); L.push(err * err); W[ba] = W[ba].map((w, i) => w + (0.25 / batch.length) * err * f[i]); });
        steps++; if (useTarget && steps % 100 === 0) Wt = W.map((w) => w.slice());
        x = clamp(nx, 0, 1); if (done) break;
      }
      rets.push(G); losses.push(ml.mean(L)); if (ep % 5 === 4) snaps.push({ W: W.map((w) => w.slice()), buf: buf.length });
    }
    return { snaps, rets, losses, q };
  }
  R({
    id: "ml-dqn", svg: true, group: "Machine Learning", title: "Deep Q-networks: Q-learning with a function, a replay buffer and a target network",
    link: ML + "11_Reinforcement_Learning/04_Deep_Q_Networks/", steps: 60, rate: 5, seed: 2,
    params: [{ id: "tgt", label: "target network", min: 0, max: 1, value: 1, fmt: (v) => (v ? "on" : "off") }, { id: "rep", label: "experience replay", min: 0, max: 1, value: 1, fmt: (v) => (v ? "on" : "off") }],
    phases: [
      { name: "Too many states for a table", text: "The agent's position x is a continuous number between 0 and 1, so a Q-table is impossible. Instead a <b>function</b> Q(x, a) is learned (here a small linear model on 12 bump features; in a DQN, a neural network). Reaching x = 0 pays +0.3 quickly; reaching x = 1 pays +1 but takes longer. Each step costs −0.01; γ = 0.95." },
      { name: "Replay buffer and target network", text: "Every experience (x, a, r, x′) goes into a <b>replay buffer</b>; training uses random mini-batches from it, which breaks the correlation between consecutive steps. The learning target r + γ max Q′(x′, ·) uses a <b>target network</b>, a copy of the weights that is refreshed only every 100 steps, so the target does not chase itself." },
      { name: "The learned values", text: "The two curves are Q(x, left) and Q(x, right). Where the purple curve (right) is higher, the agent goes right. After training it heads for +1 from almost everywhere. Switch off the replay buffer: learning from each step only once, in order, the agent learns much worse. In this tiny problem the target network makes little difference; with deep networks it is essential for stability." },
    ],
    phase: byK([0, 8, 36]),
    init(S, r) { S.run = dqnRun(r, S.params.tgt, S.params.rep, 300); S.sm = S.run.rets.map((_, i) => ml.mean(S.run.rets.slice(Math.max(0, i - 19), i + 1))); },
    readouts(S, k) { const ep = (k + 1) * 5, sn = S.run.snaps[k], xs = Array.from({ length: 41 }, (_, i) => i / 40), right = xs.filter((x) => { const v = S.run.q(sn.W, x); return v[1] > v[0]; }).length / xs.length; return [["episodes", ep], ["replay buffer size", sn.buf], ["avg return, last 20 episodes", S.sm[ep - 1].toFixed(3)], ["share of positions where it goes right", pct(right)]]; },
    draw(V, S, k) {
      const sn = S.run.snaps[k], xs = Array.from({ length: 81 }, (_, i) => i / 80), qs = xs.map((x) => S.run.q(sn.W, x));
      const P = V.plot({ x: 60, y: 20, w: 330, h: 230, xr: [0, 1], yr: [-0.2, 1.1] }).axes({ xl: "position x", yl: "Q(x, a)", xt: [0, 0.5, 1], yt: [0, 0.5, 1] });
      V.polyline(xs.map((x, i) => [P.X(x), P.cy(qs[i][0])]), "orange", 2.5); V.polyline(xs.map((x, i) => [P.X(x), P.cy(qs[i][1])]), "purple", 2.5);
      xs.forEach((x, i) => { if (i % 4 === 0) V.text(P.X(x), P.y + P.h - 8, qs[i][1] > qs[i][0] ? "→" : "←", qs[i][1] > qs[i][0] ? "purple" : "orange", { size: 11, anchor: "middle" }); });
      V.text(P.X(0) + 4, P.y + 12, "+0.3 at x = 0", "orange", { size: 10 }); V.text(P.X(1) - 4, P.y + 12, "+1 at x = 1", "purple", { size: 10, anchor: "end" });
      V.text(70, 290, "Q(x, left)", "orange", { size: 11, bold: true }); V.text(150, 290, "Q(x, right)", "purple", { size: 11, bold: true });
      const ep = (k + 1) * 5, Q = V.plot({ x: 440, y: 40, w: 170, h: 150, xr: [0, 300], yr: [0, 0.6] }).axes({ xl: "episode", yl: "return (avg of 20)", xt: [0, 150, 300], yt: [0, 0.3, 0.6], grid: false });
      V.text(440, 24, "learning curve", "ink", { bold: true, size: 11 });
      V.polyline(S.sm.slice(0, ep).map((v, i) => [Q.X(i + 1), Q.cy(v)]), "blue", 2);
      V.text(440, 250, "replay buffer", "faint", { size: 11 }); V.meter(440, 262, 150, sn.buf / 2000, "blue", String(sn.buf));
      V.text(440, 300, `target network: ${S.params.tgt ? "on" : "off"}`, "faint", { size: 11 }); V.text(440, 318, `experience replay: ${S.params.rep ? "on" : "off"}`, "faint", { size: 11 });
    },
  });

  // ======================================================== RL 5. Policy gradients (REINFORCE on a bandit)
  const ARM_MEANS = [1.0, 1.5, 2.0], ARM_SD = 1.0, OFFSET = 4;
  function pgRun(r, lr, baseline, updates, clipEps = 0, epochs = 1, batch = 8) {
    let th = [0, 0, 0], b = 0; const hist = [];
    for (let u = 0; u < updates; u++) {
      const pi = softmax(th), samp = Array.from({ length: batch }, () => { const x = r(); const a = x < pi[0] ? 0 : x < pi[0] + pi[1] ? 1 : 2; return [a, OFFSET + ARM_MEANS[a] + r.normal() * ARM_SD, pi[a]]; });
      for (let e = 0; e < epochs; e++) {
        const cur = softmax(th), g = [0, 0, 0], bm = ml.mean(samp.map((q) => q[1])), bs = ml.std(samp.map((q) => q[1])) || 1;
        samp.forEach(([a, rw, pold]) => { const A = baseline === 2 ? (rw - bm) / bs : rw - (baseline ? b : 0), ratio = cur[a] / pold; if (clipEps && ((A > 0 && ratio > 1 + clipEps) || (A < 0 && ratio < 1 - clipEps))) return; for (let j = 0; j < 3; j++) g[j] += (clipEps ? ratio : 1) * A * ((j === a ? 1 : 0) - cur[j]) / batch; });
        th = th.map((t, j) => t + lr * g[j]);
      }
      if (baseline) b = 0.9 * b + 0.1 * ml.mean(samp.map((s) => s[1]));
      hist.push(softmax(th));
    }
    return hist;
  }
  R({
    id: "ml-policy-gradient", svg: true, group: "Machine Learning", title: "Policy gradients: make good actions more likely",
    link: ML + "11_Reinforcement_Learning/05_Policy_Gradients/", steps: 60, rate: 5, seed: 8,
    params: [{ id: "lr", label: "learning rate", min: 0.005, max: 0.1, step: 0.005, value: 0.05, fmt: (v) => v.toFixed(3) }, { id: "base", label: "subtract a baseline", min: 0, max: 1, value: 1, fmt: (v) => (v ? "yes" : "no") }],
    phases: [
      { name: "A policy is a set of probabilities", text: "Three slot machines (arms) pay on average 5.0, 5.5 and 6.0 coins, with lots of noise. Instead of learning values, the agent directly learns a <b>policy</b>: the probability of pulling each arm (softmax of 3 preferences). It starts at ⅓ each." },
      { name: "REINFORCE", text: "Pull arms, then push up the log-probability of each action in proportion to the reward it got: <b>θ ← θ + α · r · ∇ log π(a)</b>. Actions that paid well become more likely." },
      { name: "The baseline cuts the noise", text: "All rewards here are positive, so without a baseline <b>every</b> action is pushed up and only the differences slowly win: learning is noisy. Subtracting the running average reward (the <b>baseline</b>) pushes better-than-usual actions up and worse ones down. It does not change the direction of learning on average, but it makes runs far more consistent: compare how widely the thin lines (20 independent runs) spread with and without it." },
    ],
    phase: byK([0, 6, 30]),
    init(S, r) {
      const runs = Array.from({ length: 20 }, () => pgRun(r, S.params.lr, S.params.base, 120)); S.runs = runs;
      S.avg = Array.from({ length: 120 }, (_, u) => [0, 1, 2].map((j) => ml.mean(runs.map((h) => h[u][j]))));
      S.best = Array.from({ length: 120 }, (_, u) => runs.map((h) => h[u][2]));
      const other = Array.from({ length: 20 }, () => pgRun(r, S.params.lr, 1 - S.params.base, 120));
      S.otherBest = Array.from({ length: 120 }, (_, u) => ml.mean(other.map((h) => h[u][2])));
    },
    u(k) { return Math.min(119, k * 2); },
    readouts(S, k) { const u = this.u(k), p = S.avg[u]; const worse = (arr) => arr.filter((v) => ml.argmax(v) !== 2).length; return [["update", u + 1], ["avg π(best arm), 20 runs", pct(p[2])], ["spread across runs (std)", pct(ml.std(S.best[u]))], ["runs favouring a worse arm", `${worse(S.runs.map((h) => h[u]))} of 20`], [`avg π(best), ${S.params.base ? "without" : "with"} baseline`, pct(S.otherBest[u])]]; },
    draw(V, S, k) {
      const u = this.u(k), p = S.avg[u];
      V.text(20, 20, "average policy", "ink", { bold: true, size: 12 });
      ["arm A (5.0)", "arm B (5.5)", "arm C (6.0)"].forEach((nm, j) => { const x = 40 + j * 90; V.rect(x, 250 - 200 * p[j], 54, 200 * p[j], CL[j], { rx: 4 }); V.text(x + 27, 268, nm, "ink", { size: 10, anchor: "middle" }); V.text(x + 27, 244 - 200 * p[j], pct(p[j]), "ink", { size: 11, anchor: "middle", bold: true }); });
      V.line(30, 250, 310, 250, "faint", 1);
      const P = V.plot({ x: 380, y: 40, w: 230, h: 220, xr: [0, 120], yr: [0, 1] }).axes({ xl: "update", yl: "π(best arm)", xt: [0, 60, 120], yt: [0, 0.5, 1], grid: false });
      V.text(380, 24, "each line = one run", "ink", { bold: true, size: 11 });
      for (let run = 0; run < 20; run++) V.polyline(S.best.slice(0, u + 1).map((b, i) => [P.X(i + 1), P.Y(b[run])]), "green", 1, { opacity: 0.3 });
      V.polyline(S.avg.slice(0, u + 1).map((v, i) => [P.X(i + 1), P.Y(v[2])]), "green", 3);
      if (k >= 30) V.polyline(S.otherBest.slice(0, u + 1).map((v, i) => [P.X(i + 1), P.Y(v)]), "faint", 2, { "stroke-dasharray": "5 4" });
      V.text(386, 300, "thick = average of 20 runs", "green", { size: 10 }); if (k >= 30) V.text(386, 316, `dashed = ${S.params.base ? "without" : "with"} baseline`, "faint", { size: 10 });
    },
  });

  // ======================================================== RL 6. PPO clipping
  R({
    id: "ml-ppo", svg: true, group: "Machine Learning", title: "Actor-critic and PPO: big, safe policy updates with a clipped objective",
    link: ML + "11_Reinforcement_Learning/06_Actor_Critic_and_PPO/", steps: 50, rate: 4, seed: 8,
    params: [{ id: "eps", label: "clip range ε", min: 0.05, max: 0.5, step: 0.05, value: 0.2, fmt: (v) => v.toFixed(2) }],
    phases: [
      { name: "The ratio", text: "PPO reuses a batch of experience for several gradient steps. It tracks the <b>ratio</b> r = π<sub>new</sub>(a) ÷ π<sub>old</sub>(a): how much more (or less) likely the action has become since the batch was collected. The <b>advantage</b> A (from a learned critic) says whether the action was better (A > 0) or worse (A < 0) than expected." },
      { name: "The clipped objective", text: "The objective is min(r·A, clip(r, 1−ε, 1+ε)·A). For a good action (left), once r passes 1 + ε the objective goes flat: there is <b>no gain</b> in making it even more likely in this update. For a bad action (right), it goes flat below 1 − ε. This stops one batch from changing the policy too much." },
      { name: "Why it matters", text: "Right: the same 3-arm bandit, with a large step size and 8 gradient steps on every batch. The chart shows how far the policy moves in each update (KL divergence, averaged over 20 runs). Without clipping (grey), the very first batch throws the policy far; with PPO clipping (green), every update stays small and predictable, and the runs still end on the best arm. With a neural-network policy, one such wild jump can destroy hours of learning." },
    ],
    phase: byK([0, 10, 30]),
    init(S, r) {
      const kl = (a, b) => sum(a.map((v, i) => v * Math.log(v / b[i])));
      const run = (clip) => { const runs = Array.from({ length: 20 }, () => pgRun(r, 2, 2, 60, clip, 8, 16)); const jumps = runs.map((h) => h.map((q, i) => kl(i ? h[i - 1] : [1 / 3, 1 / 3, 1 / 3], q))); return { avg: Array.from({ length: 60 }, (_, u) => ml.mean(runs.map((h) => h[u][2]))), kl: Array.from({ length: 60 }, (_, u) => ml.mean(jumps.map((j) => j[u]))), first: ml.mean(jumps.map((j) => j[0])), maxJ: Math.max(...jumps.flat()) }; };
      S.plain = run(0); S.ppo = run(S.params.eps);
    },
    readouts(S, k) { const u = Math.min(59, Math.max(0, (k - 30) * 3)); return [["clip range", `${(1 - S.params.eps).toFixed(2)} … ${(1 + S.params.eps).toFixed(2)}`], ["size of the first update (KL): no clip / PPO", `${S.plain.first.toFixed(3)} / ${S.ppo.first.toFixed(3)}`], ["largest single update: no clip / PPO", `${S.plain.maxJ.toFixed(3)} / ${S.ppo.maxJ.toFixed(3)}`], ["π(best arm) after 60 updates: no clip / PPO", `${pct(S.plain.avg[59])} / ${pct(S.ppo.avg[59])}`]]; },
    draw(V, S, k) {
      const e = S.params.eps, panel = (x0, A, title) => {
        const P = V.plot({ x: x0, y: 36, w: 150, h: 150, xr: [0, 2], yr: A > 0 ? [0, 2] : [-2, 0] }).axes({ xl: "ratio r", xt: [0, 1, 2], yt: A > 0 ? [0, 1, 2] : [-2, -1, 0], grid: false });
        V.text(x0 + 75, 22, title, "ink", { bold: true, size: 11, anchor: "middle" });
        V.rect(P.X(1 - e), P.y, P.X(1 + e) - P.X(1 - e), P.h, "green", { rx: 0, opacity: 0.1 });
        P.curve((x) => x * A, "faint", 1.5, 40, { "stroke-dasharray": "4 3" });
        if (k >= 10) P.curve((x) => Math.min(x * A, clamp(x, 1 - e, 1 + e) * A), "green", 3, 80);
      };
      panel(40, 1, "good action (A = +1)"); panel(230, -1, "bad action (A = −1)");
      V.text(40, 226, "dashed = r·A (unclipped), green = PPO objective, band = 1 ± ε", "faint", { size: 10 });
      if (k >= 30) {
        const u = Math.min(59, (k - 30) * 3), lk = (v) => Math.log10(Math.max(v, 1e-5)), P = V.plot({ x: 440, y: 36, w: 170, h: 200, xr: [0, 60], yr: [-5, 1] }).axes({ xl: "update", yl: "log₁₀ policy change (KL)", xt: [0, 30, 60], yt: [-4, -2, 0], grid: false });
        V.text(440, 22, "how far each update moves the policy", "ink", { bold: true, size: 11 });
        V.polyline(S.plain.kl.slice(0, u + 1).map((v, i) => [P.X(i + 1), P.cy(lk(v))]), "faint", 2.5); V.polyline(S.ppo.kl.slice(0, u + 1).map((v, i) => [P.X(i + 1), P.cy(lk(v))]), "green", 2.5);
        V.text(446, 292, "no clipping", "faint", { size: 11, bold: true }); V.text(530, 292, "PPO", "green", { size: 11, bold: true });
      }
    },
  });

  // ======================================================== APPLICATION 1. Breast-cancer screening threshold
  R({
    id: "ml-app-screening", svg: true, group: "Machine Learning", title: "Screening: choosing a threshold from the cost of each mistake",
    link: ML + "12_Real_World_Applications/01_Breast_Cancer_Screening/", steps: 40, rate: 4, seed: 1,
    params: [{ id: "cost", label: "a missed cancer costs this many false alarms", min: 1, max: 50, step: 1, value: 10 }],
    phases: [
      { name: "Real model, real test set", text: "These are the predicted probabilities of a logistic regression for the 171 test patients of the scikit-learn breast-cancer dataset (orange = malignant, blue = benign)." },
      { name: "Cost of each threshold", text: "A missed cancer (FN) is far worse than a false alarm (FP) that leads to an extra test. Set how many false alarms one miss is worth. For every threshold, the curve shows the total cost = FN × cost + FP." },
      { name: "Pick the cheapest threshold", text: "The purple line marks the threshold with the lowest total cost. When misses are expensive, it moves left: more patients are flagged, fewer cancers are missed. Choosing a threshold is a business and medical decision, not just a modelling one." },
    ],
    phase: byK([0, 10, 24]),
    init(S) {
      S.d = BC_TEST; S.thr = Array.from({ length: 99 }, (_, i) => (i + 1) / 100);
      S.cm = S.thr.map((t) => ml.confusion(S.d.map((v) => v[0]), S.d.map((v) => v[1]), t));
      S.costs = S.cm.map((c) => c.fn * S.params.cost + c.fp); S.best = S.costs.indexOf(Math.min(...S.costs));
      S.i50 = 49;
    },
    readouts(S) { const c = S.cm[S.best], c5 = S.cm[S.i50]; return [["cheapest threshold", S.thr[S.best].toFixed(2)], ["at it: missed cancers / false alarms", `${c.fn} / ${c.fp}`], ["at 0.50: missed / false alarms", `${c5.fn} / ${c5.fp}`], ["total cost: cheapest vs 0.50", `${S.costs[S.best]} vs ${S.costs[S.i50]}`]]; },
    draw(V, S, k) {
      const H = V.plot({ x: 50, y: 20, w: 560, h: 110, xr: [0, 1], yr: [0, 1] }).axes({ xl: "predicted probability of malignant", xt: [0, 0.25, 0.5, 0.75, 1], grid: false });
      S.d.forEach((v, i) => V.dot(H.X(v[0]), H.Y(v[1] ? 0.72 : 0.28) + (((i * 37) % 21) - 10) * 1.3, 3.2, CL[v[1]], { opacity: 0.8 }));
      if (k < 10) return;
      const mx = Math.max(...S.costs), P = V.plot({ x: 50, y: 180, w: 560, h: 140, xr: [0, 1], yr: [0, mx * 1.05] }).axes({ xl: "threshold", yl: "total cost", xt: [0, 0.25, 0.5, 0.75, 1], grid: false });
      V.polyline(S.thr.map((t, i) => [P.X(t), P.Y(S.costs[i])]), "red", 2.5);
      V.line(P.X(0.5), P.y, P.X(0.5), P.y + P.h, "faint", 1, { "stroke-dasharray": "4 3" }); V.line(H.X(0.5), H.y, H.X(0.5), H.y + H.h, "faint", 1, { "stroke-dasharray": "4 3" });
      if (k >= 24) { const t = S.thr[S.best]; V.line(P.X(t), P.y, P.X(t), P.y + P.h, "purple", 2.5); V.line(H.X(t), H.y, H.X(t), H.y + H.h, "purple", 2.5); V.label(P.X(t), P.y + 10, "cheapest " + t.toFixed(2), "purple", { size: 10 }); }
    },
  });

  // ======================================================== APPLICATION 2. Diabetes progression regression
  const DFEAT = ["BMI only", "BMI + blood pressure", "BMI + blood pressure + s5 (blood serum)"];
  R({
    id: "ml-app-diabetes", svg: true, group: "Machine Learning", title: "Predicting diabetes progression: from one feature to three",
    link: ML + "12_Real_World_Applications/02_Diabetes_Progression/", steps: 40, rate: 4, seed: 11,
    params: [{ id: "f", label: "features", min: 0, max: 2, step: 1, value: 2, fmt: (v) => DFEAT[v] }],
    phases: [
      { name: "The data", text: "442 real patients (scikit-learn's diabetes dataset). The target is a measure of disease progression one year after a baseline visit. Left: BMI against progression. A clear trend, with a lot of scatter." },
      { name: "Fit on 300, test on 142", text: "A linear regression is trained on 300 patients and tested on the other 142. Right: predicted against actual progression for the test patients. Points on the diagonal are perfect predictions; red lines are the errors." },
      { name: "More useful features", text: "Add blood pressure and s5 (a blood-serum measurement). The test R² and the average error improve, but much of the variation stays unexplained: real medical data is noisy, and an honest model says so." },
    ],
    phase: byK([0, 10, 24]),
    init(S, r) {
      const idx = ml.shuffle(r, DIABETES.map((_, i) => i)), tr = idx.slice(0, 300), te = idx.slice(300);
      const feats = (row, f) => [row[0], row[1], row[2]].slice(0, f + 1), cols = [0, 1, 2].map((j) => DIABETES.map((d) => d[j])), mu = cols.map(ml.mean), sd = cols.map(ml.std);
      const z = (row, f) => feats(row, f).map((v, j) => (v - mu[j]) / sd[j]);
      S.fits = [0, 1, 2].map((f) => { const w = ml.lstsq(tr.map((i) => [1, ...z(DIABETES[i], f)]), tr.map((i) => DIABETES[i][3]), 1e-6); const pred = te.map((i) => ml.dot(w, [1, ...z(DIABETES[i], f)])), y = te.map((i) => DIABETES[i][3]), m = ml.mean(y); return { w, pred, y, r2: 1 - sum(pred.map((p, i) => (p - y[i]) ** 2)) / sum(y.map((v) => (v - m) ** 2)), mae: ml.mean(pred.map((p, i) => Math.abs(p - y[i]))) }; });
      S.base = ml.mean(S.fits[0].y.map((v) => Math.abs(v - ml.mean(tr.map((i) => DIABETES[i][3])))));
      S.mu = mu; S.sd = sd;
    },
    readouts(S) { const F = S.fits[S.params.f]; return [["features", DFEAT[S.params.f]], ["test R²", F.r2.toFixed(3)], ["mean absolute error", F.mae.toFixed(1)], ["error if we always guess the average", S.base.toFixed(1)]]; },
    draw(V, S, k) {
      const P = V.plot({ x: 50, y: 20, w: 250, h: 280, xr: [17, 43], yr: [20, 350] }).axes({ xl: "BMI", yl: "progression after 1 year", xt: [20, 30, 40], yt: [50, 150, 250, 350] });
      DIABETES.forEach((d) => V.dot(P.X(d[0]), P.Y(d[3]), 2.6, "blue", { opacity: 0.55 }));
      const w = S.fits[0].w; P.curve((x) => w[0] + w[1] * (x - S.mu[0]) / S.sd[0], "orange", 2.5, 10);
      if (k < 10) return;
      const F = S.fits[k >= 24 ? S.params.f : 0], Q = V.plot({ x: 370, y: 20, w: 240, h: 280, xr: [20, 350], yr: [20, 350] }).axes({ xl: "actual progression", yl: "predicted", xt: [50, 150, 250, 350], yt: [50, 150, 250, 350] });
      V.line(Q.X(20), Q.Y(20), Q.X(350), Q.Y(350), "faint", 1.2, { "stroke-dasharray": "5 4" });
      F.y.forEach((y, i) => { V.line(Q.X(y), Q.cy(F.pred[i]), Q.X(y), Q.Y(y), "red", 0.8, { opacity: 0.4 }); V.dot(Q.X(y), Q.cy(F.pred[i]), 3, "purple"); });
      V.text(490, 14, `test patients · R² ${F.r2.toFixed(2)}`, "ink", { bold: true, size: 11, anchor: "middle" });
    },
  });

  // ======================================================== APPLICATION 3. Customer segmentation
  function kmeansN(r, X, K, iters = 30) {
    const C = [X[Math.floor(r() * X.length)]];
    while (C.length < K) { const d = X.map((x) => Math.min(...C.map((c) => ml.d2(x, c)))), s = sum(d); let u = r() * s, i = 0; while (u > d[i]) { u -= d[i]; i++; } C.push(X[Math.min(i, X.length - 1)]); }
    let cent = C.map((c) => c.slice()), lab = [];
    for (let it = 0; it < iters; it++) { lab = X.map((x) => ml.argmax(cent.map((c) => -ml.d2(x, c)))); cent = cent.map((c, j) => { const m = X.filter((_, i) => lab[i] === j); return m.length ? c.map((_, d) => ml.mean(m.map((x) => x[d]))) : c; }); }
    return { lab, cent };
  }
  const SEGS = [[60, 2, 300], [20, 10, 1500], [200, 1, 150], [35, 5, 4000]];
  R({
    id: "ml-app-segmentation", svg: true, group: "Machine Learning", title: "Customer segmentation with recency, frequency and spend",
    link: ML + "12_Real_World_Applications/03_Customer_Segmentation/", steps: 40, rate: 4, seed: 9,
    params: [{ id: "K", label: "number of segments k", min: 2, max: 6, step: 1, value: 4 }],
    phases: [
      { name: "RFM features", text: "A synthetic shop with 240 customers (made up for teaching, generated from 4 hidden customer types). For each: <b>recency</b> (days since last purchase), <b>frequency</b> (orders per year) and <b>spend</b> (₹ per year). Spend is skewed, so we use log(spend), and standardise all three." },
      { name: "k-means on 3 features", text: "k-means groups customers in the 3-feature space. The plot shows two of the three features; colours are the segments found." },
      { name: "Describe each segment", text: "Each segment is summarised by its average customer (bars, as standard scores: above 0 = more than average). Marketing turns these into names: loyal big spenders, lapsed customers, and so on. The silhouette score (higher is better) helps choose k." },
    ],
    phase: byK([0, 10, 24]),
    init(S, r) {
      S.c = Array.from({ length: 240 }, (_, i) => { const t = i % 4, s = SEGS[t]; return [Math.max(1, s[0] * Math.exp(r.normal() * 0.35)), Math.max(1, Math.round(s[1] * Math.exp(r.normal() * 0.3))), s[2] * Math.exp(r.normal() * 0.35), t]; });
      const F = S.c.map((c) => [c[0], c[1], Math.log(c[2])]), mu = [0, 1, 2].map((j) => ml.mean(F.map((f) => f[j]))), sd = [0, 1, 2].map((j) => ml.std(F.map((f) => f[j])));
      S.Z = F.map((f) => f.map((v, j) => (v - mu[j]) / sd[j]));
      const km = kmeansN(r, S.Z, S.params.K); S.lab = km.lab; S.cent = km.cent;
      const D = (i, j) => Math.sqrt(ml.d2(S.Z[i], S.Z[j]));
      S.sil = ml.mean(S.Z.map((_, i) => { const own = S.Z.map((_, j) => j).filter((j) => j !== i && S.lab[j] === S.lab[i]); if (!own.length) return 0; const a = ml.mean(own.map((j) => D(i, j))); const b = Math.min(...[...Array(S.params.K).keys()].filter((c) => c !== S.lab[i]).map((c) => { const m = S.Z.map((_, j) => j).filter((j) => S.lab[j] === c); return m.length ? ml.mean(m.map((j) => D(i, j))) : Infinity; })); return (b - a) / Math.max(a, b); }));
      S.sizes = [...Array(S.params.K).keys()].map((c) => S.lab.filter((l) => l === c).length);
    },
    readouts(S) { return [["segments", S.params.K], ["customers per segment", S.sizes.join(" / ")], ["silhouette score", S.sil.toFixed(3)]]; },
    draw(V, S, k) {
      const P = V.plot({ x: 50, y: 20, w: 300, h: 290, xr: [0, 20], yr: [4.5, 9.2] }).axes({ xl: "orders per year", yl: "log(spend per year)", xt: [0, 5, 10, 15, 20], yt: [5, 6, 7, 8, 9] });
      S.c.forEach((c, i) => V.dot(P.X(Math.min(20, c[1]) + ((i * 13) % 7 - 3) * 0.06), P.cy(Math.log(c[2])), 3.4, k < 10 ? "faint" : CL[S.lab[i] % 6], { opacity: 0.8 }));
      if (k < 24) return;
      V.text(400, 18, "average customer per segment", "ink", { bold: true, size: 11 });
      ["recency", "orders", "spend"].forEach((h, j) => V.text(470 + j * 52, 38, h, "faint", { size: 10, anchor: "middle" }));
      S.cent.forEach((c, i) => { const y = 64 + i * 46; V.dot(400, y, 6, CL[i % 6]); V.text(410, y + 4, `${S.sizes[i]}`, "ink", { size: 10 }); c.forEach((v, j) => { const x = 470 + j * 52; V.line(x, y - 16, x, y + 16, "grid", 1); V.rect(v >= 0 ? x : x + 20 * Math.max(-2, v), y - 6, 20 * Math.min(2, Math.abs(v)), 12, CL[i % 6], { rx: 2 }); }); });
    },
  });

  // ======================================================== APPLICATION 4. Recommender (matrix factorisation)
  const NU = 12, NM = 10, MOVIES = ["Action 1", "Action 2", "Action 3", "Comedy 1", "Comedy 2", "Comedy 3", "Drama 1", "Drama 2", "Sci-fi 1", "Sci-fi 2"];
  R({
    id: "ml-app-recommender", svg: true, group: "Machine Learning", title: "Recommendations by matrix factorisation",
    link: ML + "12_Real_World_Applications/04_Recommender_Systems/", steps: 60, rate: 5, seed: 5,
    params: [{ id: "rank", label: "number of hidden taste factors", min: 1, max: 5, step: 1, value: 2 }, { id: "lam", label: "regularisation λ", min: 0, max: 0.3, step: 0.02, value: 0.12, fmt: (v) => v.toFixed(2) }],
    phases: [
      { name: "A sparse rating table", text: "12 users × 10 films (synthetic). Each user has rated only some films (numbers); blank cells are unknown. Some of the known ratings are hidden as a test set (outlined)." },
      { name: "Factorise", text: "Give each user a short vector of tastes and each film a vector of traits (the <b>factors</b>). The predicted rating is their dot product plus averages. Gradient descent adjusts all vectors to match the known ratings, with a penalty λ on their size." },
      { name: "Fill the gaps", text: "The filled table predicts every blank cell; the highest predictions for unseen films are the recommendations. Compare test error with the simple \"film average\" baseline. Too many factors with no regularisation overfits the few ratings." },
    ],
    phase: byK([0, 8, 40]),
    init(S, r) {
      const ut = Array.from({ length: NU }, () => [r.normal(), r.normal()]), mt = MOVIES.map((m) => (m.startsWith("Action") ? [1.2, 0] : m.startsWith("Comedy") ? [-1.2, 0.2] : m.startsWith("Drama") ? [0, 1.2] : [0.6, -1]));
      S.true = ut.map((u) => mt.map((m) => clamp(Math.round(3 + 0.9 * (u[0] * m[0] + u[1] * m[1]) + r.normal() * 0.3), 1, 5)));
      S.obs = []; S.test = [];
      for (let u = 0; u < NU; u++) for (let m = 0; m < NM; m++) { const x = r(); if (x < 0.6) S.obs.push([u, m, S.true[u][m]]); else if (x < 0.75) S.test.push([u, m, S.true[u][m]]); }
      const mu = ml.mean(S.obs.map((o) => o[2])), K = S.params.rank, lam = S.params.lam;
      let P = Array.from({ length: NU }, () => Array.from({ length: K }, () => r.normal() * 0.1)), Q = Array.from({ length: NM }, () => Array.from({ length: K }, () => r.normal() * 0.1)), bu = new Array(NU).fill(0), bm = new Array(NM).fill(0);
      const pred = (u, m) => mu + bu[u] + bm[m] + ml.dot(P[u], Q[m]), rmse = (set) => Math.sqrt(ml.mean(set.map(([u, m, v]) => (pred(u, m) - v) ** 2)));
      const mAvg = MOVIES.map((_, m) => { const v = S.obs.filter((o) => o[1] === m).map((o) => o[2]); return v.length ? ml.mean(v) : mu; });
      S.baseRmse = Math.sqrt(ml.mean(S.test.map(([u, m, v]) => (mAvg[m] - v) ** 2)));
      S.snaps = [];
      for (let ep = 0; ep < 60 * 5; ep++) {
        ml.shuffle(r, S.obs).forEach(([u, m, v]) => { const e = v - pred(u, m), lr = 0.03; bu[u] += lr * (e - lam * bu[u]); bm[m] += lr * (e - lam * bm[m]); for (let f = 0; f < K; f++) { const pu = P[u][f], qm = Q[m][f]; P[u][f] += lr * (e * qm - lam * pu); Q[m][f] += lr * (e * pu - lam * qm); } });
        if (ep % 5 === 4) S.snaps.push({ M: Array.from({ length: NU }, (_, u) => MOVIES.map((_, m) => pred(u, m))), tr: rmse(S.obs), te: rmse(S.test) });
      }
      S.isObs = new Set(S.obs.map((o) => o[0] + "," + o[1])); S.isTest = new Set(S.test.map((o) => o[0] + "," + o[1]));
    },
    readouts(S, k) { const sn = S.snaps[k], best = S.snaps.reduce((b, s, i) => (s.te < S.snaps[b].te ? i : b), 0); return [["epoch", (k + 1) * 5], ["train RMSE", sn.tr.toFixed(3)], ["test RMSE", sn.te.toFixed(3)], ["film-average baseline test RMSE", S.baseRmse.toFixed(3)], ["lowest test RMSE (epoch)", `${S.snaps[best].te.toFixed(3)} (${(best + 1) * 5})`]]; },
    draw(V, S, k) {
      const sn = S.snaps[k], cs = 22, x0 = 66, y0 = 66;
      MOVIES.forEach((m, j) => V.text(x0 + j * cs + cs / 2, y0 - 6, m, "faint", { size: 9, anchor: "start", rotate: -50 }));
      for (let u = 0; u < NU; u++) {
        V.text(x0 - 6, y0 + u * cs + cs / 2 + 3, "user " + (u + 1), "faint", { size: 9, anchor: "end" });
        for (let m = 0; m < NM; m++) {
          const key = u + "," + m, x = x0 + m * cs, y = y0 + u * cs, obs = S.isObs.has(key), tst = S.isTest.has(key), v = sn.M[u][m];
          if (obs) { V.rect(x, y, cs - 2, cs - 2, "purple", { rx: 2, opacity: 0.12 + 0.17 * (S.true[u][m] - 1) }); V.text(x + cs / 2 - 1, y + cs / 2 + 3, String(S.true[u][m]), "ink", { size: 10, anchor: "middle", bold: true }); }
          else if (k >= 8) { V.rect(x, y, cs - 2, cs - 2, "orange", { rx: 2, opacity: clamp(0.06 + 0.15 * (v - 1), 0.04, 0.7) }); V.text(x + cs / 2 - 1, y + cs / 2 + 3, clamp(v, 1, 5).toFixed(1), "ink", { size: 8, anchor: "middle", mono: true, opacity: 0.8 }); }
          else V.rect(x, y, cs - 2, cs - 2, "grid", { rx: 2 });
          if (tst) V.rect(x, y, cs - 2, cs - 2, "red", { outline: true, rx: 2, "stroke-width": 1.6 });
        }
      }
      const ymax = Math.max(1.6, S.baseRmse * 1.3), Q = V.plot({ x: 430, y: 60, w: 180, h: 180, xr: [0, 300], yr: [0, ymax] }).axes({ xl: "epoch", yl: "RMSE", xt: [0, 150, 300], grid: false });
      V.text(430, 44, "error", "ink", { bold: true, size: 11 });
      V.line(Q.X(0), Q.Y(S.baseRmse), Q.X(300), Q.Y(S.baseRmse), "faint", 1.2, { "stroke-dasharray": "4 3" }); V.text(Q.X(300), Q.Y(S.baseRmse) - 6, "film average", "faint", { size: 9, anchor: "end" });
      V.polyline(S.snaps.slice(0, k + 1).map((s, i) => [Q.X((i + 1) * 5), Q.cy(s.tr)]), "blue", 2); V.polyline(S.snaps.slice(0, k + 1).map((s, i) => [Q.X((i + 1) * 5), Q.cy(s.te)]), "orange", 2);
      V.text(436, 290, "train", "blue", { size: 11, bold: true }); V.text(486, 290, "test (red outlines)", "orange", { size: 11, bold: true });
      V.text(436, 312, "purple = known rating, orange = predicted", "faint", { size: 10 });
    },
  });
})();
