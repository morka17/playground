import { Request, Response, NextFunction } from 'express';
import jwt from 'jsonwebtoken';
import { Role } from '@prisma/client';
import envConfig from '../../config/env.config';
import { Context } from '../types/context.types';
import { generateRequestId } from '../../utils/utils.context';

// Middleware to attach context to all requests
// export const attachContext: RequestHandler = (req: Request, res: Response, next: NextFunction): void => {
//   req.context = createContext();
//   next();
// };

export const authenticate = async (
  req: Request,
  _res: Response,
  next: NextFunction  
): Promise<void> => {
  try {
    const token = req.headers.authorization?.split(' ')[1];
    if (!token) {
      throw {
        success: false,
        message: 'Authentication required',
        code: 401,
        timestamp: new Date().toISOString(),
        errors: [],
      }
    }

    const decoded = jwt.verify(token, envConfig.jwtSecret!) as {
      userId: string;
      email: string;
      role: Role;
      isActive: boolean;
    };
    
    // TODO: Uncomment this LINE if any exploit maybe found 
    // const user = await prisma.user.findUnique({
    //   where: { id: decoded.userId },
    //   select: {
    //     id: true,
    //     email: true,
    //     role: true,
    //     isActive: true,
    //   },
    // });

    // if (!user || !user.isActive) {
    //   throw createHttpError(401, 'User not found or inactive');
    // }

   
    req.context = {
      user: decoded as Context['user'], 
      requestId: generateRequestId(),
      timestamp: Date.now(),
    };

    next();
  } catch (error) {
    if (error instanceof jwt.JsonWebTokenError) {
      next({
        success: false,
        message: 'Invalid or expired token',
        code: 401,
        timestamp: new Date().toISOString(),
        errors: [],
      });
    } else {
      next(error);
    }
  }
};

export const authorize = (...roles: Role[]) => {
  return (req: Request, res: Response, next: NextFunction): void => {
    if (!req.context.user) {
      throw {
        success: false,
        message: 'Authentication required',
        code: 401,
        timestamp: new Date().toISOString(),
        errors: [],
      }
    }

    if (!roles.includes(req.context.user.role)) {
      throw {
        success: false,
        message: 'Insufficient permissions',
        code: 403,
        timestamp: new Date().toISOString(),
        errors: [],
      }
    }

    next();
  };
};

