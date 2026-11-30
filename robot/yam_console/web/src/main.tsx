import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { startMockRollout } from "./lib/rollout";
import { connect } from "./lib/store";
import "./theme.css";

connect();
startMockRollout();
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
