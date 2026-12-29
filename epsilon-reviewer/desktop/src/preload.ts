import type {
  BridgeCall,
  ReviewerBridge,
} from "@epsilon-reviewer/protocol/bridge";
import { contextBridge, ipcRenderer, webUtils } from "electron";

const call = (name: BridgeCall, ...args: unknown[]) =>
  ipcRenderer.invoke(name, ...args);

const bridge: ReviewerBridge = {
  invoke: (command, request, body) => call("invoke", command, request, body),
  pathForFile: (file) => webUtils.getPathForFile(file),
  settings: () => call("settings"),
  setLanguage: (language) => call("setLanguage", language),
  chooseResultsDirectory: () => call("chooseResultsDirectory"),
  exportResult: (resultId) => call("exportResult", resultId),
};

contextBridge.exposeInMainWorld("epsilonReviewer", bridge);
