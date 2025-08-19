import { PrismaClient } from "@prisma/client";

// Declare global variable to store the Prisma instance
declare global {
  var __prisma: PrismaClient | undefined;
}

// Create singleton instance
const prisma = globalThis.__prisma || new PrismaClient();

// In development, store the instance globally to prevent multiple instances
// during hot reloads
if (process.env['NODE_ENV'] === "development") {
  globalThis.__prisma = prisma;
}

export default prisma;