import { Request, Response, NextFunction } from 'express';
import { AuthService } from './auth.service';
import type {
  RegisterDTO,
  LoginDTO,
  ResetPasswordDTO,
  ChangePasswordDTO,
  ForgotPasswordDTO,
  VerifyEmailDTO,
  RefreshTokenDTO,
  GoogleSignInDTO,
  SendVerificationEmailDTO,
} from './auth.dto';

export class AuthController {
 
  /**
   * Register a new user
  */
  public static async register(
    req: Request<{}, {}, RegisterDTO>,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try {
      const result = await AuthService.register(req.body);
      res.status(201).json(result);
    } catch (error: any) {
        next(error);
    }
  }


  
  public static async login(
    req: Request<{}, {}, LoginDTO>,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try {
      const result = await AuthService.login(req.body);
      res.json(result);
    } catch (error: any) {
       next(error);
    }
  }

  
  public static async refreshToken(
    req: Request<{}, {}, RefreshTokenDTO>,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try {
      const result = await AuthService.refreshToken(req.body);
      res.json(result);
    } catch (error: any) {
      next(error);
    }
  }

  
  public static async verifyEmail(
    req: Request<{}, {}, VerifyEmailDTO>,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try { 
      await AuthService.verifyEmail(req.body);
      res.json({
        success: true,
        message: 'Email verified successfully',
        timestamp: new Date().toISOString(),
      });
    } catch (error: any) {
      next(error);
    }
  }


  public static async forgotPassword(
    req: Request<{}, {}, ForgotPasswordDTO>,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try {
      const result = await AuthService.forgotPassword(req.body);
      res.json(result);
    } catch (error: any) {
      next(error);
    }
  }


  public static async resetPassword(
    req: Request<{}, {}, ResetPasswordDTO>,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try {
      await AuthService.resetPassword(req.body);
      res.json(
        {
          success: true,
          message: 'Password reset successfully',
          timestamp: new Date().toISOString(),
        }
      );
    } catch (error: any) {
      next(error);
    }
  }


  public static async changePassword(
    req: Request<{}, {}, ChangePasswordDTO>,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try {
      if (!req.context.user?.userId) {
        res.status(401).json({ message: 'Authentication required' });
        return;
      }

      await AuthService.changePassword(req.context.user.userId, req.body);
      res.json({
        success: true,
        message: 'Password changed successfully',
        timestamp: new Date().toISOString(),
      });
    } catch (error: any) {
      next(error);
    }
  }


    public static async logout(
    req: Request,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try {
      if (!req.context.user?.userId) {
        res.status(401).json({ success: false, message: 'Authentication required', timestamp: new Date().toISOString() });
        return;
      }

      const refreshToken = (req.headers['refreshtoken'] ) as string | undefined;
      if (!refreshToken) {
        res.status(400).json({ success: false, message: 'Refresh token is required', timestamp: new Date().toISOString() });
        return;
      }

      await AuthService.logout(req.context.user.userId, refreshToken);
      res.json({ success: true, message: 'Logged out successfully', timestamp: new Date().toISOString() });
    } catch (error) {
      next(error);
    }
  }


  public static async googleSignIn(
    req: Request<{}, {}, GoogleSignInDTO>,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try {
      const result = await AuthService.googleSignIn(req.body);
      
      // Set refresh token as httpOnly cookie (optional but recommended)
      res.cookie('refreshToken', result.data?.tokens.refreshToken, {
        httpOnly: true,
        secure: process.env.NODE_ENV === 'production',
        sameSite: 'strict',
        maxAge: 7 * 24 * 60 * 60 * 1000, // 7 days
      });

      res.status(200).json(result);
    } catch (error: any) {
      next(error);
    }
  }



  public static async sendVerificationEmail(
    req: Request<{}, {}, SendVerificationEmailDTO>,
    res: Response,
    next: NextFunction
  ): Promise<void> {
    try {
      const result = await AuthService.sendVerificationEmail(req.body);
      res.json(result);
    } catch (error: any) {
      next(error);
    }
  }

} 