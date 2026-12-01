import {classify,classificationProcessing} from '../classification.js';
export const postprocess=options=>classify({...options,classes:10});
export const processing=classificationProcessing(10);
