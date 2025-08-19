import { Role } from '@prisma/client';

export interface Context {
  user?: {
    userId: string;
    email: string;
    role: Role;
    isActive: boolean;
  };
  requestId: string;
  timestamp: number;
}

export interface ContextRequest {
  context: Context;
}

