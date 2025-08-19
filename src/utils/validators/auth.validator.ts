import { z } from 'zod';
import { AuthProvider, Role } from '@prisma/client';

export const registerSchema = z.object({
  body: z.object({
    email: z.email(),
    password: z
      .string()
      .min(8, 'Password must be at least 8 characters')
      .regex(
        /^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]/,
        'Password must contain at least one uppercase letter, one lowercase letter, one number and one special character'
      ),
    phone: z.string().optional(),
    role: z.enum(Object.values(Role) as [Role, ...Role[]]),
    authProvider: z.enum(Object.values(AuthProvider) as [AuthProvider, ...AuthProvider[]]).optional(),
  }),
});

export const loginSchema = z.object({
  body: z.object({
    email: z.string().email('Invalid email address'),
    password: z.string().min(1, 'Password is required'),
  }),
});

export const resetPasswordSchema = z.object({
  body: z.object({
    email: z.email('Invalid email address'),
    token: z.string().min(1, 'Token is required'),
    newPassword: z
      .string()
      .min(8, 'Password must be at least 8 characters')
      .regex(
        /^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]/,
        'Password must contain at least one uppercase letter, one lowercase letter, one number and one special character'
      ),
  }),
});

export const changePasswordSchema = z.object({
  body: z.object({
    oldPassword: z.string().min(1, 'Current password is required'),
    newPassword: z
      .string()
      .min(8, 'Password must be at least 8 characters')
      .regex(
        /^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]/,
        'Password must contain at least one uppercase letter, one lowercase letter, one number and one special character'
      ),
  }),
});

export const forgotPasswordSchema = z.object({
  body: z.object({
    email: z.email('Invalid email address'),
  }),
});

export const verifyEmailSchema = z.object({
  body: z.object({
    email: z.email('Invalid email address'),
    token: z.string().min(1, 'Token is required'),
  }),
});

export const refreshTokenSchema = z.object({
  body: z.object({
    refreshToken: z.string().min(1, 'Refresh token is required'),
  }),
}); 

export const googleSignInSchema = z.object({
  body: z.object({
    idToken: z.string().min(1, 'Google ID token is required'),
    accessToken: z.string().optional(),
  }),
});

export const sendVerificationEmailSchema = z.object({
  body: z.object({
    email: z.email('Invalid email address'),
    verificationType: z.enum(['EMAIL', 'PHONE', 'RESET_PASSWORD']),
  }),
});

export const logoutSchema = z.object({
  headers: z.object({
    refreshtoken: z.string().min(1, 'Refresh token is required'),
  }),
});

export const authHeadersSchema = z.object({
  headers: z.object({
    authorization: z.string().min(1, 'Authorization token is required'),
  }),
});
