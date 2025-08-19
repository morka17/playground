import { Request, Response, NextFunction } from 'express';
import { ZodObject, ZodError } from 'zod';

interface ValidationError {
  field: string;
  code: string;
  message: string;
  expected?: string;
  received?: string;
}

interface ValidationErrorResponse {
  success: false;
  message: string;
  errors: ValidationError[];
  timestamp: string;
}

export const validateRequest = (schema: ZodObject<any>) => {
  return async (req: Request, res: Response, next: NextFunction) => {
    try {
      await schema.parseAsync({
        headers: req.headers,
        body: req.body,
        query: req.query,
        params: req.params,
      });
      next();
    } catch (error) {
      if (error instanceof ZodError) {
        // Transform Zod errors into a more user-friendly format
        const validationErrors: ValidationError[] = error.issues.map((issue) => {
          const field = issue.path.slice(1).join('.'); // Remove first element (body/query/params)
          
          return {
            field: field || 'unknown',
            code: issue.code,
            message: issue.message,
            // expected: issue. expected?.toString(),
            // received: issue.received?.toString(),
          };
        });

        const errorResponse: ValidationErrorResponse = {
          success: false,
          message: 'Validation failed',
          errors: validationErrors,
          timestamp: new Date().toISOString(),
        };

   
        // Send response directly instead of using next()
        return res.status(400).json(errorResponse);
      } else {
        // Handle unexpected errors
        console.error('Unexpected validation error:', error);
        return res.status(500).json({
          success: false,
          message: 'Internal server error during validation',
          timestamp: new Date().toISOString(),
        });
      }
    }
  };
};