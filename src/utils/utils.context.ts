import { Context } from "../core/types/context.types";

export const createContext = (): Context => {
  return {
    // user: userData,
    requestId: generateRequestId(),
    timestamp: Date.now(),
  };
};

// Helper function to generate a unique request ID
export const generateRequestId = (): string => {
  return `req_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
};